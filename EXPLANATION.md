Focus AI 完全解説

このドキュメントは、集中度測定AIシステムの仕組みを、コードの一行一行のレベルまで説明したものです。

1. システム全体の流れ

Chromebook のカメラ
→ ブラウザが2秒ごとに1枚の写真を撮る (JavaScript)
→ JPEG画像をBase64文字列に変換してWi-Fi経由で送信
→ Mac mini の Flask サーバー (Python) が受け取る
→ Base64を画像データに戻す (base64 + OpenCV)
→ 色の並びをBGRからRGBに変換 (OpenCV)
→ MediaPipe Pose が体の33個の関節点を検出
→ 鼻と肩の座標から特徴量を計算
→ Random Forest (scikit-learn) が集中してる確率を予測
→ 0〜100のスコアをJSONで返す
→ ブラウザが直近10回分の移動平均で滑らかにする
→ 数字・色・グラフ (Chart.js) で表示
→ 低い状態が30秒続いたら音で知らせる

なぜこの構成か: Mac mini にはカメラが無く、Chromebook にはAIを動かすだけの性能が無い。だから「カメラは Chromebook、計算は Mac mini」と役割分担している。

2. ファイル構成

app.py — Flaskサーバー本体。骨格検出と集中度予測を行う
train.py — 集めたデータからAIモデルを学習させる
templates/index.html — ブラウザ側。カメラ・グラフ・UI・音
training_data.json — 自分で集めた学習データ 2640件
model.joblib — 学習済みのAIモデル
.gitignore — GitHubにアップしないファイルの指定
README.md — プロジェクトの説明書（英語）

3. app.py の解説
読み込み部分

from flask import Flask, render_template, request, jsonify

Flaskから4つの部品を持ってくる。
Flask はアプリ本体を作るためのクラス。
render_template はHTMLファイルを読み込んで返す機能。
request はブラウザから届いたデータを受け取る入れ物。
jsonify はPythonの辞書をJSON形式に変換して返す機能。

import base64, numpy as np, cv2, mediapipe as mp, json, os, joblib

base64 は文字列と生データを相互変換する。JSONは文字しか送れないので必要。
numpy は大量の数値を高速に扱うライブラリ。
cv2 (OpenCV) は画像処理ライブラリ。
mediapipe はGoogleが作った、体や顔を検出するAIライブラリ。
json はデータをファイルに保存・読込するため。
os はファイルが存在するか確認するため。
joblib は学習済みAIモデルを保存・読込するため。
datetime は記録した時刻を残すため。

初期化部分

app = Flask(name)

アプリ本体を1つ作る。name は「このファイル自身の名前」で、Flaskがファイルの場所を把握するために使う。

pose = mp.solutions.pose.Pose(min_detection_confidence=0.5)

骨格検出AIを1つ準備する。min_detection_confidence=0.5 は「AIが50%以上の自信を持った時だけ検出成功とみなす」という設定。高くすると厳しく、低くすると誤検出が増える。

model = joblib.load("model.joblib")
FEATURE_NAMES = ["nose_x", "nose_y", "shoulder_x", "shoulder_y", "head_drop", "head_forward"]

学習済みAIをファイルから復元する。FEATURE_NAMES の順番は train.py と完全に一致していなければならない。AIは「1番目の数字は鼻のx座標」と覚えているので、順番が違うと全く見当違いの予測をしてしまう。

データ保存の関数

def save_record(features, label):

1件分の記録を辞書として作る。datetime.now().isoformat() は時刻を 2026-08-16T14:56:56 のような標準的な文字列に変換する。

if os.path.exists("training_data.json"):
with open("training_data.json", "r") as f:
records = json.load(f)

すでにファイルがあれば、今までのデータを全部読み込む。with open(...) as f: は「ファイルを開いて、処理が終わったら自動的に閉じる」という書き方。閉じ忘れを防げる。

json.dump(records, f, ensure_ascii=False, indent=2)

新しい記録を末尾に追加して、ファイルに書き戻す。ensure_ascii=False は日本語をそのまま保存する設定。indent=2 は読みやすく2文字分の字下げをする設定。

トップページ

@app.route("/")
def index():
return render_template("index.html")

@app.route("/") はデコレータという書き方。「URLの / にアクセスが来たら、直後の関数を実行する」という登録をしている。render_template は templates フォルダの中からHTMLを探して返す。

解析エンドポイント

@app.route("/analyze", methods=["POST"])

/analyze という窓口を作る。methods=["POST"] は「データを送りつけてくるタイプの通信だけ受け付ける」という指定。GETは「ちょうだい」、POSTは「これ受け取って」という違いがある。

data = request.get_json()
image_data = data["image"]

届いたJSONを辞書として受け取り、"image" というラベルの中身（写真データの文字列）を取り出す。角括弧はその中の1つを取り出す記号。

header, encoded = image_data.split(",", 1)

届いた文字列は data:image/jpeg;base64,あいうえお... という形。カンマで2つに切り分けて、前半（形式の説明）を header に、後半（本体）を encoded に入れる。1 は「1回だけ切る」の意味。

binary_data = base64.b64decode(encoded)

Base64という「画像を文字だけで表す方式」から、元の生データに戻す。

np_arr = np.frombuffer(binary_data, dtype=np.uint8)

ただのバイト列を、numpyが扱える「数字の列」に整理する。dtype=np.uint8 は「各数字は0〜255の整数」という指定で、画像の色の値の標準的な表し方。この時点ではまだ写真ではなく、ただの数字の並び。

frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

圧縮されたJPEGデータを解凍して、本物の「縦×横×色」の画像データにする。ここで初めて「画像」になる。

rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

OpenCVは色を「青緑赤(BGR)」の順で扱う昔からの癖がある。MediaPipeは「赤緑青(RGB)」を期待するので、並び替える。これを忘れると、AIが変な色の画像を見ることになり精度が落ちる。

result = pose.process(rgb_frame)

ここが本番。AIに「この画像から体を見つけて」と実行させる。

特徴量の計算

lm = result.pose_landmarks.landmark
nose = lm[0]
left_shoulder = lm[11]
right_shoulder = lm[12]

MediaPipeの33点は番号が決まっていて、0番が鼻、11番が左肩、12番が右肩。

if left_shoulder.visibility > right_shoulder.visibility:
shoulder = left_shoulder
else:
shoulder = right_shoulder

横から撮ると片方の肩は体に隠れる。MediaPipeは隠れた部分も推測して座標を返すが、visibility（どれくらいハッキリ見えているか、0〜1）が低くなる。だから、よりハッキリ見えている方の肩を採用する。これが横向き撮影に対応するための工夫。

features = {
"nose_x": round(nose.x, 3),
"nose_y": round(nose.y, 3),
"shoulder_x": round(shoulder.x, 3),
"shoulder_y": round(shoulder.y, 3),
"head_drop": round(nose.y - shoulder.y, 3),
"head_forward": round(nose.x - shoulder.x, 3)
}

座標は0〜1の割合で表される。画面の左端が0、右端が1、上が0、下が1。

重要なのは後半2つ。これは生の座標ではなく、そこから自分で設計した指標である。
head_drop は鼻が肩よりどれだけ下にあるか、つまりうつむき具合。
head_forward は鼻が肩よりどれだけ前にあるか、つまり前かがみ具合。

生データをそのまま使うのではなく、意味のある指標を作ることを「特徴量エンジニアリング」と呼ぶ。機械学習で最も重要な工程の一つ。実際、この head_forward がAIにとって最も重要な判断材料（重要度38.5%）になった。

予測

row = [[features[name] for name in FEATURE_NAMES]]
proba = model.predict_proba(row)[0][1]
score = round(proba * 100)

[features[name] for name in FEATURE_NAMES] は「リスト内包表記」という書き方で、FEATURE_NAMESの順に値を並べる。

外側の二重角括弧が必要なのは、scikit-learnが「複数件をまとめて予測する」のを前提にしているため。1件だけでも「1件入りのリスト」の形にする必要がある。

predict_proba は確率を返す。predict だと0か1しか返さないので、集中曲線を描くには不向き。結果は [[休憩の確率, 集中の確率]] の形なので、[0] で1件目、[1] で集中の確率を取り出す。

4. train.py の解説

X = []
y = []
for record in records:
features = record["features"]
X.append([features[name] for name in FEATURE_NAMES])
y.append(record["label"])

X が「問題」（6つの数値）、y が「答え」（1=集中、0=休憩）。機械学習では慣習的に、入力を大文字X、出力を小文字yと書く。

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

データを8割の練習用と2割のテスト用に分ける。

なぜ分けるのか。練習に使った問題でテストしたら、丸暗記でも100点が取れてしまう。初めて見る問題で試して初めて、本当の実力が測れる。これを怠ると「過学習したモデルを優秀だと勘違いする」という典型的な失敗をする。

test_size=0.2 は2割をテスト用にという指定。
random_state=42 は分け方をランダムだが再現可能にする指定。同じ数字を指定すれば、何度実行しても同じ分け方になる。
stratify=y は集中と休憩の比率を、両方のグループで保つという指定。

model = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42)

ランダムフォレストという手法を使う。これは「たくさんの決定木（Yes/Noの質問を繰り返して結論を出す木）を作って、多数決で判断する」という考え方。

例えば1本の木は、こういう判断をする。
head_forward は 0.15 より大きいか。
Yesなら、次に nose_y は 0.4 より小さいか。
Yesなら集中している、Noなら休憩している。
最初がNoなら休憩している。

これを100本作って多数決を取ることで、1本だけでは起きてしまう偏りを打ち消す。

n_estimators=100 は木を100本作るという指定。
max_depth=10 は各木の質問は最大10段階までという指定。深すぎると訓練データを丸暗記してしまう（過学習）。
class_weight="balanced" はデータの偏りを自動補正する指定。集中1790件に対して休憩850件と偏っているので、少ない方を重く扱ってバランスを取る。これが無いと「全部『集中』と答えれば正解率68%」という怠けたモデルになってしまう。

model.fit(X_train, y_train)

学習の瞬間。問題と答えを見せて、AIがパターンを見つける。

y_pred = model.predict(X_test)
accuracy_score(y_test, y_pred)

テスト用データ（AIが一度も見たことがない528件）で実力を測る。結果は正解率97.7%だった。

classification_report はさらに詳しい指標を出す。
precision（適合率）は「集中」と判定したうち、本当に集中だった割合。
recall（再現率）は実際に集中していたもののうち、正しく見つけられた割合。
f1-score はprecisionとrecallの調和平均で、総合力を表す。

model.feature_importances_

AIがどの数値を重視したかを教えてくれる。結果は以下の通り。

head_forward 38.5%
nose_x 23.7%
head_drop 13.9%
shoulder_y 11.5%
nose_y 7.6%
shoulder_x 4.9%

自分で立てた「集中が切れると後ろに倒れる」という仮説が、データによって実証された瞬間だった。

joblib.dump(model, "model.joblib")

学習済みモデルをファイルに保存。これで app.py から読み込んで使える。毎回学習し直す必要がなくなる。

5. index.html の解説
CSS（見た目）

html, body { height: 100%; overflow: hidden; }
body { display: grid; grid-template-columns: 340px 1fr; }

CSS Grid で画面を左右に分割。左340pxがサイドバー、1fr は「余った幅を全部使う」という意味でグラフ領域になる。overflow: hidden でスクロールを禁止し、必ず画面内に収める。

.score { font-size: 96px; font-weight: 200; letter-spacing: -0.04em; }

巨大だが細い文字。太いと圧迫感が出るので、大きくするなら細くする。letter-spacing を負にして文字間を詰めると、数字が塊として見えて読みやすくなる。

.score.high { color: #0071e3; }
.score.mid { color: #ff9500; }
.score.low { color: #ff3b30; }

色で状態を伝える。文字を読まなくても、色だけで「今どうなのか」が分かる。

移動平均

function smooth(newScore) の中身。

直近10回（20秒分）の平均を取る。これを「スライディングウィンドウ（滑る窓）」と呼ぶ。push で末尾に追加し、10個を超えたら shift で先頭（一番古いもの）を削除する。常に「直近10個」だけが残る。

なぜ必要か。1フレームだけの判定はノイズが多い。首を伸ばした、資料を探した、という一瞬の動きでスコアが乱高下してしまう。平均を取ることで、一瞬の変化は埋もれ、継続的な変化だけが現れる。

他の手法とも比較した。
単純移動平均（採用）は反応速度は普通、説明のしやすさは最高、外れ値への強さは良い。
指数移動平均(EMA)は反応速度が最高だが、説明がやや難しい。
中央値フィルタは外れ値に最も強いが、値が飛び飛びになる。
状態機械は最も正確だが、実装が複雑。

説明のしやすさを重視して単純移動平均を選んだ。

音アラート

function checkAlert(score) の中身。

lowStreak は低いスコアが何回連続したかを数える変数。15回連続（30秒間）で初めて音を鳴らす。alerted フラグで、一度鳴らしたら集中に戻るまで鳴らさないようにしている。これが無いと30秒ごとに鳴り続けて逆に邪魔になる。スコアが戻ったらカウントをリセットする。

これが「首を伸ばしただけで鳴ってしまう問題」の解決策。

function beep() の中身。

音声ファイルを一切使わず、Web Audio API で波形を合成している。
createOscillator() は音の波を作る発振器。
type = "sine" はサイン波で、最も柔らかく耳に優しい。
frequency.value = 660 は660Hzで、おおよそ「ミ」の音。
exponentialRampToValueAtTime は音量を指数的に変化させる。急に鳴ると驚くので、0.05秒でフェードイン、0.6秒でフェードアウトさせている。

6. 苦労した点と、その解決
Python 3.14 で mediapipe が入らない

エラーメッセージは Could not find a version that satisfies the requirement mediapipe。

MediaPipeは内部にC++で書かれた処理を持ち、Pythonのバージョンごとにビルドが必要。3.14は新しすぎて未対応だった。Homebrewで Python 3.11 を追加インストールし、そちらでvenvを作り直して解決。

教訓は「最新版が常に正しいわけではない」ということ。使いたいライブラリが対応しているバージョンを選ぶ必要がある。

Chrome がカメラを許可しない

平文HTTPでは、Chromeがセキュリティ上カメラアクセスをブロックする。chrome://flags の unsafely-treat-insecure-origin-as-secure にサーバーのURLを登録して解決した。

データの不均衡

最初のデータは集中1790件に対して休憩70件で、25対1という極端な偏りだった。このまま学習すると「常に集中と答えれば96%正解」という怠けたモデルになる。休憩データを850件まで増やし、class_weight="balanced" も併用して解決した。

姿勢だけでは判断できないケース

「首が疲れて後ろに倒れる」と「集中が切れて後ろに倒れる」は姿勢が同じ。移動平均と30秒の継続判定で、一時的な動きを無視するようにした。

骨格描画を作ったが、削除した

カメラ映像に33点の骨格を重ねて描画する機能を実装した。見た目は派手だったが、2秒間隔の更新では明らかに遅れて見え、しかも集中度の理解には全く役立たなかった。だから削除した。

見た目が良いだけの機能に、画面を割く価値はない。

7. この経験で身についたこと

開発環境について。Homebrewによるパッケージ管理、複数バージョンのPythonの共存と使い分け、仮想環境(venv)による依存関係の分離。

Web開発について。Flaskによるルーティングとエンドポイント設計、HTTP GET/POSTの違いと使い分け、JSONによるデータ交換、非同期処理（Promise、then）。

コンピュータビジョンについて。画像のエンコードとデコード（Base64、JPEG）、色空間の変換（BGRとRGB）、MediaPipeによる骨格検出。

機械学習について。教師あり学習のデータ収集設計、特徴量エンジニアリング、訓練データとテストデータの分割、ランダムフォレスト、クラス不均衡への対処、モデルの評価指標の読み方。

ネットワークについて。IPアドレスとポート番号、0.0.0.0 と 127.0.0.1 の違い、セキュアコンテキストとブラウザの制限。

バージョン管理について。git の init、add、commit、push、.gitignoreによる除外設定、Personal Access Tokenによる認証。

設計判断について。4つの平滑化手法を比較して選択したこと。機能を「追加する」だけでなく「削除する」判断をしたこと。

8. 今後やりたいこと

視線の方向とまばたきの検出。
状態機械で「首を伸ばす」と「集中が切れる」を区別すること。
学習履歴の長期分析で、何時に一番集中できるかを調べること。
micro:bitやKeyestudioセンサーとの連携。
Webダッシュボードでいつでも確認できるようにすること。

# facai（フェイシア）完全解説

facaiのコードを、1行ずつ、記号まで説明した読み物。1回20分、全部で29回。

## 読み方

1. コードを見て、行の意味を、先に自分で言ってみる
2. 説明を読んで、確かめる
3. 「自分の言葉で」に答える（声に出すか、紙に書く）
4. 大事な行を、コードを見ないで打ってみる

分からない行で止まったら、飛ばさずに、そこで聞く。

## 全体の流れ（2秒ごとにくり返す）

| 順番 | すること | どこで | 読む回 |
|---|---|---|---|
| 1 | カメラで横から1枚撮る | Chromebook（index.html） | 12・17回目 |
| 2 | 写真をJPEGにして、文字（Base64）に変えて送る | Chromebook（index.html） | 17回目 |
| 3 | 文字を、画像に戻す。色の並びを、青緑赤から赤緑青に変える | Mac mini（app.py） | 5回目 |
| 4 | 体の33個の点から、鼻と肩を選ぶ | Mac mini（app.py） | 6回目 |
| 5 | 6つの数字（特徴量）を計算する | Mac mini（app.py） | 7回目 |
| 6 | ランダムフォレストが、集中している確率を出す | Mac mini（app.py） | 8回目 |
| 7 | 直近10回（20秒分）の平均にして、数字・色・グラフで見せる | Chromebook（index.html） | 15・16・18回目 |
| 8 | 低い点が30秒続いたら、音で知らせる | Chromebook（index.html） | 14回目 |

**なぜ2台に分けた？** Mac miniにはカメラがなく、Chromebookには、AIを動かすだけの性能がない。だから「撮影はChromebook、計算はMac mini」と分けた。

## ファイル

| ファイル | 何か |
|---|---|
| app.py | サーバー。体の点を見つけて、点数をつける |
| templates/index.html | 画面。カメラ・グラフ・音 |
| train.py | 集めたデータで、AIに学ばせる |
| analyze.py | 測定の記録をまとめる |
| training_data.json | 自分で集めた学習データ（2,647件） |
| session_log.jsonl | 測定した点数の記録（3,028件） |
| model.joblib | 学習ずみのAI |
| requirements.txt | 動くことを確かめた、道具の版の一覧 |
| README.md | 英語の説明書 |
| CLAUDE.md | Claudeに読ませる説明書 |
| app_v1.py・templates/index_v1.html | いちばん最初の版 |

## 目次


**app.py**

- [1回目　道具をそろえる](#day1)（1〜9行目）
- [2回目　本体とAIを用意する](#day2)（11〜15行目）
- [3回目　学習データを1件足す](#day3)（18〜35行目）
- [4回目　点数を1行ずつ残す・入口を作る](#day4)（36〜46行目）
- [5回目　写真を受け取る](#day5)（48〜57行目）
- [6回目　鼻と、見えているほうの肩を選ぶ](#day6)（59〜68行目）
- [7回目　6つの数字を作る](#day7)（70〜81行目）
- [8回目　点数をつけて返す](#day8)（83〜103行目）

**index.html**

- [9回目　画面の骨組み](#day9)（1〜7、113〜138、298〜299行目）
- [10回目　見た目（1）左右の列と、点数の色](#day10)（8〜47行目）
- [11回目　見た目（2）カメラとボタン](#day11)（49〜112行目）
- [12回目　覚えておく変数と、カメラ](#day12)（140〜156行目）
- [13回目　グラフを作る](#day13)（158〜187行目）
- [14回目　音と、鳴らす条件](#day14)（189〜217行目）
- [15回目　ボタンの切りかえと、直近10回の平均](#day15)（219〜235行目）
- [16回目　数字・色・言葉を書きかえる](#day16)（237〜251行目）
- [17回目　写真を撮って、送る](#day17)（253〜269行目）
- [18回目　返事を受け取って、曲線を描く](#day18)（270〜297行目）

**train.py**

- [19回目　データを「問題」と「答え」に分ける](#day19)（1〜20行目）
- [20回目　練習用とテスト用に分ける](#day20)（22〜24行目）
- [21回目　100本の木に学ばせる](#day21)（26〜33行目）
- [22回目　採点して、しまう](#day22)（35〜46行目）

**analyze.py**

- [23回目　移動平均を計算する](#day23)（1〜20行目）
- [24回目　連続を数える](#day24)（23〜35行目）
- [25回目　ログを1行ずつ読む](#day25)（38〜56行目）
- [26回目　全体の成績を出す](#day26)（58〜66行目）
- [27回目　時間帯ごとに分ける](#day27)（68〜90行目）
- [28回目　学習のまとまりに切る](#day28)（92〜116行目）
- [29回目　集中がどれだけ続いたか](#day29)（118〜135行目）

---

## app.py ― サーバー（Mac miniで動く）

<a name="day1"></a>

### 1回目　道具をそろえる

app.py の 1〜9行目。`import` は、ほかの人が作った道具を借りてくる行。app.py は、9つの道具箱を使って動いている。

```python
from flask import Flask, render_template, request, jsonify
import base64
import numpy as np
import cv2
import mediapipe as mp
import json
import os
import joblib
from datetime import datetime
```

- **1行目**　flask という道具箱の中から、4つの道具だけを取り出す。
  - `from flask`：「flaskという道具箱の中から」
  - `import`：「取り出して、このファイルで使えるようにする」
  - `Flask`：Webサーバー（ブラウザからの注文に返事をするプログラム）の設計図。大文字で始まる名前は、ふつう設計図（クラス）
  - `render_template`：HTMLファイルを読んで、画面として返す道具
  - `request`：ブラウザから届いたものが入っている箱
  - `jsonify`：Pythonのデータを、ブラウザが読めるJSONの形にして返す道具
  - `,`：取り出すものを区切る記号
- **2行目**　写真を文字に変えたり、文字から戻したりする道具箱を、丸ごと借りる。
  - **import だけ**　箱を丸ごと借りる形。使うときは `base64.b64decode` のように「箱の名前.道具の名前」と書く
- **3行目**　たくさんの数字を速く計算する道具箱を借りて、np と短く呼ぶ。
  - `numpy`：数字の表をあつかう道具箱
  - `as np`：「これからは np と呼ぶ」。as は「〜として」
- **4行目**　画像をあつかう道具箱（OpenCV）を借りる。
  - `cv2`：OpenCVの、Pythonでの名前。cv は computer vision（コンピューターの目）の頭文字
- **5行目**　写真から体の点を見つける、Googleの道具箱を借りて、mp と短く呼ぶ。
  - `mediapipe`：鼻や肩の位置を見つけるAIが入っている
- **6行目**　データを文字にして保存したり、読み戻したりする道具箱を借りる。
  - `json`：`{"名前": 値}` の形で書く、データの書き方。PythonでもJavaScriptでも読める
- **7行目**　ファイルがあるかどうかなどを、パソコンに聞く道具箱を借りる。
  - `os`：operating system（パソコンを動かす土台のソフト）の頭文字
- **8行目**　学習ずみのAIを、ファイルにしまったり取り出したりする道具箱を借りる。
  - `joblib`：train.py がしまった model.joblib を、app.py が取り出すときに使う
- **9行目**　日付と時刻の道具箱から、「今は何時か」を調べる道具を取り出す。
  - **1つ目の datetime**　道具箱の名前
  - **2つ目の datetime**　中に入っている道具の名前。たまたま同じ名前

**自分の言葉で：** `import json` と `from datetime import datetime` は、どうちがう？

<details><summary>答え</summary>

`import json` は道具箱を丸ごと借りる。使うときは `json.load` のように、箱の名前を付ける。`from … import …` は中の道具を1つだけ取り出す。使うときは、箱の名前なしで `datetime.now()` と書ける。

</details>

<a name="day2"></a>

### 2回目　本体とAIを用意する

app.py の 11〜15行目。サーバーの本体、体を見つけるAI、点数をつけるAIを、はじめに1回だけ用意する。写真が届くたびに作り直すと、遅くなるから。

```python
app = Flask(__name__)
pose = mp.solutions.pose.Pose(min_detection_confidence=0.5)

model = joblib.load("model.joblib")
FEATURE_NAMES = ["nose_x", "nose_y", "shoulder_x", "shoulder_y", "head_drop", "head_forward"]
```

- **11行目**　サーバーの本体を1つ作って、app と名付ける。
  - `app`：変数（値に付けた名前）。これからは app といえば、このサーバーのこと
  - `=`：「右を作って、左の名前を付ける」。算数の「等しい」とはちがう
  - `Flask(…)`：設計図の Flask から、本物を1つ作る
  - `__name__`：このファイルの名前が自動で入る、特別な変数。直接動かしたときだけは `"__main__"` になる（8回目でまた出てくる）。前と後ろに下線が2本ずつ。Flaskが「templatesフォルダはどこか」を探す手がかりになる
- **12行目**　体の33個の点を見つけるAIを用意して、pose と名付ける。
  - `mp.solutions.pose`：mediapipe の箱 → solutions の段 → pose の段、と順に開ける。点（.）は「の中の」
  - `Pose(…)`：体を見つけるAIの設計図から、本物を作る
  - `min_detection_confidence=0.5`：「50%以上の自信があるときだけ、見つけたことにする」。min＝いちばん小さい、detection＝見つけること、confidence＝自信
- **14行目**　train.py が作った学習ずみのAIを、ファイルから取り出す。
  - `joblib.load`：joblib の箱の中の「読みこむ」道具
  - `"model.joblib"`：ファイルの名前。文字は " " で囲む
- **15行目**　AIに渡す6つの数字の名前を、順番どおりに並べておく。
  - `[ ]`：リスト。順番のある入れもの
  - `FEATURE_NAMES`：全部大文字なのは「途中で変えない」という合図
  - **並べる順番**　train.py の7行目と、まったく同じにする。AIは「1番目は鼻の横の位置」のように、順番で覚えているから

**自分の言葉で：** 12行目と14行目を、写真が届くたびに動く `analyze()` の中に書いたら、どうなる？

<details><summary>答え</summary>

動くけれど、2秒ごとにAIを作り直すので遅くなる。さらに pose は、前の写真の結果も使って体を追いかけている。毎回新しくすると、追いかけられなくなる。だから1回だけ用意して、使い回す。

</details>

<a name="day3"></a>

### 3回目　学習データを1件足す

app.py の 18〜35行目。「集中を記録」か「休憩を記録」を押している間、6つの数字と答えをセットにして保存する関数。読む → 足す → 書く、の3段階。

```python
def save_record(features, label):
    record = {
        "time": datetime.now().isoformat(),
        "features": features,
        "label": label
    }

    records = []
    if os.path.exists("training_data.json"):
        with open("training_data.json", "r") as f:
            records = json.load(f)

    records.append(record)

    with open("training_data.json", "w") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    return len(records)
```

- **18行目**　save_record という名前の「手順のまとまり」（関数）を作る。
  - `def`：define（決める）の略。「ここから関数を作る」
  - `save_record`：自分で付けた名前。save＝保存する、record＝記録
  - `(features, label)`：受け取るもの。6つの数字と、答え
  - `:`：「この下の、字下げした部分が中身」という合図
- **19行目**　1件分の記録を、辞書の形で作りはじめる。
  - `{`：辞書のはじまり。「名前: 値」の組を入れていく
- **20行目**　time という名前で、今の時刻を入れる。
  - `"time":`：左が名前、: の右が値
  - `datetime.now()`：今の日付と時刻を調べる。( ) は「実行する」
  - `.isoformat()`：2027-01-05T17:30:00 のような、世界共通の文字の形にする
  - `,`：「まだ次の組がある」
- **21行目**　features という名前で、受け取った6つの数字を入れる。
  - **左の "features"**　文字。辞書の中での名前
  - **右の features**　変数。18行目で受け取った中身
- **22行目**　label という名前で、答え（集中＝1、休憩＝0）を入れる。
  - `label`：ラベル。「この写真の正解」を書いた名札
- **23行目**　辞書はここまで。
- **25行目**　今までの記録を入れるリストを、空で用意する。
  - `records`：record の複数形。1件が record、全部が records
- **26行目**　もし保存ファイルがもうあるなら、字下げした2行をする。
  - `if`：「もし〜なら」
  - `os.path.exists(…)`：ファイルがあるか調べる。あれば True（はい）、なければ False（いいえ）
  - **なぜ調べる？**　いちばんはじめはファイルがない。調べずに開くと、エラーで止まる
- **27行目**　ファイルを「読む」ために開いて、f と呼ぶ。
  - `open(名前, "r")`：ファイルを開く。"r" は read（読む）
  - `as f`：開いたファイルを f と呼ぶ
  - `with`：字下げの部分が終わったら、自動でファイルを閉じてくれる
- **28行目**　ファイルの中身を読んで、Pythonのリストに戻す。
  - `json.load`：JSONの文字を、リストや辞書に戻す
- **30行目**　リストの最後に、今回の1件を足す。
  - `.append( )`：「最後に足す」
- **32行目**　同じファイルを、今度は「書く」ために開く。
  - `"w"`：write（書く）。開いたとたんに中身が空になる。だから、先に全部読んでおいた
- **33行目**　全部の記録を、JSONの文字にしてファイルに書く。
  - `json.dump(何を, どこへ)`：書き出す。load の反対
  - `ensure_ascii=False`：日本語を記号に変えず、そのまま書く
  - `indent=2`：人が読みやすいように、2文字ずつ字下げする
- **35行目**　今の記録の数を、呼んだ場所へ返す。
  - `return`：「これを返して、関数を終わる」
  - `len( )`：入っている数を数える。length（長さ）の略

**自分の言葉で：** もし32行目（"w" で開く）を、27行目（"r" で読む）より先に実行したら、今までの記録はどうなる？

<details><summary>答え</summary>

全部消える。"w" で開くと、その瞬間に中身が空になるから。「読む → 足す → 書く」の順番が大切。

</details>

<a name="day4"></a>

### 4回目　点数を1行ずつ残す・入口を作る

app.py の 36〜46行目。前半は、測った点数をファイルの最後に1行ずつ足す関数。後半は、ブラウザに画面を返す「入口」。

```python
def save_session(score):
    entry = {
        "time": datetime.now().isoformat(),
        "score": score
    }
    with open("session_log.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")

@app.route("/")
def index():
    return render_template("index.html")
```

- **36行目**　点数を1つ受け取って、ログ（記録）に残す関数を作る。
  - `save_session`：session は「1回の測定のまとまり」
  - `(score)`：受け取るのは点数だけ
- **37行目**　1行分の記録を、辞書で作りはじめる。
  - `entry`：記録の1つ
- **38行目**　今の時刻を入れる。20行目と同じ書き方。
- **39行目**　点数を入れる。
- **40行目**　辞書はここまで。
- **41行目**　ログのファイルを、「最後に書き足す」形で開く。
  - `"a"`：append（足す）。前の中身は消えない。ファイルがなければ、新しく作られる
  - `.jsonl`：1行に1件ずつJSONを書く形。最後の l は line（行）
- **42行目**　1件分を文字にして、最後に改行を付けて書く。
  - `f.write( )`：文字をファイルに書く
  - `json.dumps( )`：辞書を文字にする。s は string（文字）。ファイルに直接書くのが dump、文字にするだけが dumps
  - `+ "\n"`：改行をくっつける。\\n は「ここで行を変える」という印
- **44行目**　「/ に来たら、すぐ下の関数を動かす」と、サーバーに登録する。
  - `@`：下の関数に、はたらきを付け足す印（デコレータ）
  - `route`：道。どの住所に来たら何をするか
  - `"/"`：いちばん上のページ。http://…:5000/ の、最後の / のこと
- **45行目**　トップページを返す関数を作る。
  - `index`：「入口のページ」によく付ける名前
  - `()`：受け取るものはない
- **46行目**　templatesフォルダの index.html を、画面として返す。
  - `render_template`：templatesフォルダの中から探す決まり。だから index.html は、そこに置く

**自分の言葉で：** 学習データは「全部読んで、全部書く」。ログは「最後に1行足す」。2秒ごとに増え続けるのに向いているのは、どっち？ なぜ？

<details><summary>答え</summary>

最後に1行足すほう。何件たまっても、書くのは1行だけだから、速さが変わらない。全部読み書きするほうは、件数が増えるほど遅くなる。

</details>

<a name="day5"></a>

### 5回目　写真を受け取る

app.py の 48〜57行目。届いたのは「とても長い文字」。それを、文字 → 生データ → 数字の列 → 画像、と順番に戻していく。

```python
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    image_data = data["image"]
    header, encoded = image_data.split(",", 1)
    binary_data = base64.b64decode(encoded)
    np_arr = np.frombuffer(binary_data, dtype=np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb_frame)
```

- **48行目**　/analyze に写真が届いたら、下の関数を動かすと登録する。
  - `"/analyze"`：写真を送る先の住所。analyze＝調べる
  - `methods=["POST"]`：受け付ける送り方。POSTは「データを送る」、GETは「ページをもらう」
- **49行目**　写真を調べて、点数を返す関数を作る。
- **50行目**　ブラウザが送ったJSONを、Pythonの辞書にして受け取る。
  - `request`：届いたものが入っている箱
  - `.get_json()`：中のJSONを、辞書に変えて取り出す
- **51行目**　辞書から、image という名前の中身（写真の文字）を取り出す。
  - `data["image"]`：「data の中の image」。[ ] に名前を入れて取り出す
- **52行目**　「,」のところで2つに切って、前を header、後ろを encoded に入れる。
  - `.split(",", 1)`：「,」で切る。1 は「1回だけ切る」
  - `header, encoded =`：2つの値を、2つの名前にいっぺんに入れる
  - **届く文字の形**　`data:image/jpeg;base64,/9j/4AAQ…` 前が「何のデータか」の説明、後ろが写真の本体
- **53行目**　文字に変えてあった写真を、元の生データに戻す。
  - `base64`：どんなデータも、64種類の文字だけで表す方法
  - `b64decode`：decode＝元に戻す
- **54行目**　生データを、0〜255の数字の列として見る。
  - `np.frombuffer`：データのかたまりを、numpyの数字の列にする
  - `dtype=np.uint8`：数字の種類。uint8 は、0〜255の整数
- **55行目**　JPEG（小さくした写真）を広げて、縦×横×色の画像にする。
  - `imdecode`：image（画像）を decode（元に戻す）
  - `cv2.IMREAD_COLOR`：「色つきで読む」という指定
  - **気をつけること**　カメラの準備ができる前は空の写真が届いて、この行でエラーになる。17回目で直し方を考える
- **56行目**　色の並びを、青・緑・赤から、赤・緑・青に変える。
  - `cvtColor`：convert color。色の表し方を変える
  - `COLOR_BGR2RGB`：「BGRからRGBへ」。2 は to（〜へ）のだじゃれ
  - **なぜ？**　OpenCVは青・緑・赤の順、MediaPipeは赤・緑・青の順で考えるから
- **57行目**　体を見つけるAIに画像を渡して、結果を受け取る。
  - `pose`：12行目で用意したAI
  - `.process( )`：「処理する」。ここで33個の点を探す

**自分の言葉で：** 52〜56行目で、写真はどんな順番で形が変わる？

<details><summary>答え</summary>

長い文字 →（52）本体だけの文字 →（53）生データ →（54）0〜255の数字の列 →（55）画像・青緑赤の順 →（56）画像・赤緑青の順。

</details>

<a name="day6"></a>

### 6回目　鼻と、見えているほうの肩を選ぶ

app.py の 59〜68行目。見つかった33個の点から、鼻と、はっきり見えているほうの肩だけを使う。

```python
if result.pose_landmarks:
    lm = result.pose_landmarks.landmark
    nose = lm[0]
    left_shoulder = lm[11]
    right_shoulder = lm[12]

    if left_shoulder.visibility > right_shoulder.visibility:
        shoulder = left_shoulder
    else:
        shoulder = right_shoulder
```

- **59行目**　もし体の点が見つかっていたら、字下げした部分をする。
  - `pose_landmarks`：見つけた33個の点。landmark＝目印
  - **見つからなかったとき**　None（何もない）が入る。if の中では「いいえ」のあつかいになる
- **60行目**　33個の点のリストを取り出して、lm と短く呼ぶ。
- **61行目**　0番の点を取り出す。MediaPipeでは、0番が鼻と決まっている。
  - `[0]`：リストの番号は、0から数える
- **62行目**　11番は左肩。
  - `left_shoulder`：left＝左、shoulder＝肩
- **63行目**　12番は右肩。
- **65行目**　もし左肩のほうが、右肩よりはっきり見えていたら。
  - `.visibility`：どれくらい見えているか。0〜1の数字
  - `>`：「左のほうが大きい」
- **66行目**　左肩を使う。
- **67行目**　そうでなければ。（同じ大きさのときも、こちらになる）
- **68行目**　右肩を使う。

**自分の言葉で：** 横から撮ると、片方の肩は体にかくれる。それでも MediaPipe は両方の位置を返す。なぜ visibility で選ぶ？

<details><summary>答え</summary>

かくれた肩の位置は、AIの「たぶんここ」という予想だから、ずれやすい。visibility が大きいほうは、本当に見えている点なので信用できる。

</details>

**同じ考えの情オリの問題：** [三方比較](https://atcoder.jp/contests/joi2023yo1b/tasks/joi2023_yo1b_b)（JOI 2022/2023 一次予選 第2回・問題2）。65行目は「大きい・それ以外」の2つに分ける。この問題は「小さい・同じ・大きい」の3つに分ける。

<details><summary>ヒント</summary>

1. 使うのは if と elif と else。
2. 「小さい」と「同じ」を調べたら、残りは1つしかない。
3. 「同じか」を調べる記号は `==`。`=` が1つだと「入れる」になる。

</details>

<a name="day7"></a>

### 7回目　6つの数字を作る

app.py の 70〜81行目。点の位置から、AIに渡す6つの数字を作る。後ろの2つは「引き算」で作った、姿勢を表す数字。この研究でいちばん大事な部分。

```python
    features = {
        "nose_x": round(nose.x, 3),
        "nose_y": round(nose.y, 3),
        "shoulder_x": round(shoulder.x, 3),
        "shoulder_y": round(shoulder.y, 3),
        "head_drop": round(nose.y - shoulder.y, 3),
        "head_forward": round(nose.x - shoulder.x, 3)
    }
    detected = True
else:
    features = {}
    detected = False
```

- **70行目**　6つの数字を入れる辞書を、作りはじめる。
  - `features`：特徴。AIが見分ける手がかりになる数字のこと（特徴量）
- **71行目**　鼻の横の位置を、小数第3位までにして入れる。
  - `nose.x`：鼻の横の位置。画面の左はしが0、右はしが1
  - `round(数, 3)`：小数第3位までに丸める
- **72行目**　鼻の縦の位置。
  - `nose.y`：いちばん上が0、いちばん下が1。下に行くほど大きい（数学のグラフと逆）
- **73行目**　肩の横の位置。
- **74行目**　肩の縦の位置。
- **75行目**　鼻の縦から、肩の縦を引く。鼻が下がるほど大きくなる（うつむき度）。
  - `nose.y - shoulder.y`：ふつう鼻は肩より上にあるので、マイナスになる。うつむくほど0に近づく
- **76行目**　鼻の横から、肩の横を引く。鼻が肩より前に出るほど大きくなる（前かがみ度）。
  - **あなたのデータの平均**　集中は 0.236、休憩は −0.016
  - **気をつけること**　画面の中で、右を向いて座ったときの式。カメラを反対側に置くと、プラスとマイナスが入れかわる
- **77行目**　辞書はここまで。
- **78行目**　「見つかった」という印を付ける。
  - `True`：「はい」を表す値
- **79行目**　体の点が見つからなかったら。59行目の if とセット。
- **80行目**　数字は空っぽにする。
- **81行目**　「見つからなかった」という印を付ける。
  - `False`：「いいえ」を表す値

**自分の言葉で：** 鼻と肩の位置がもう入っているのに、なぜ引き算した数字も入れる？

<details><summary>答え</summary>

位置だけだと、いすやカメラが少し動いただけで変わってしまう。鼻と肩の「差」にすると、どこに座っても姿勢そのものを表せる。実際、知らない録画での正解率は、差の2つだけを使ったほうが高かった（89.3%。6つ全部だと86.4%）。録画が12本と少ないので、まだ「そうかもしれない」まで。前かがみ度1つだけならどうなるかは、21回目で自分で試せる。

</details>

**同じ考えの情オリの問題：** [計算](https://atcoder.jp/contests/joi2021yo1c/tasks/joi2021_yo1c_a)（JOI 2020/2021 一次予選 第3回・問題1）。足し算と引き算の結果を、名前を付けて入れておき、あとで比べる。

<details><summary>ヒント</summary>

1. A+B と A−B を、それぞれ変数に入れる。
2. 大きいほうは `max( )`、小さいほうは `min( )` で選べる。if で書いてもいい。
3. B がマイナスだと、A−B のほうが大きくなる。入力例2で確かめよう。

</details>

<a name="day8"></a>

### 8回目　点数をつけて返す

app.py の 83〜103行目。6つの数字をAIに見せて、「集中している確率」を点数にし、ブラウザへ返す。最後に、サーバーを動かしはじめる。

```python
    score = None
    if detected:
        row = [[features[name] for name in FEATURE_NAMES]]
        proba = model.predict_proba(row)[0][1]
        score = round(proba * 100)
        save_session(score)
    mode = data.get("mode")
    count = None
    if detected and mode in ["1", "0"]:
        count = save_record(features, int(mode))

    return jsonify({
        "detected": detected,
        "features": features,
        "count": count,
        "score": score
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
```

- **83行目**　点数を「まだない」にしておく。
  - `None`：「何もない」を表す特別な値。0とはちがう
- **84行目**　体が見つかったときだけ、点数をつける。
- **85行目**　6つの数字を決まった順番に並べて、AIに渡せる形にする。
  - `for name in FEATURE_NAMES`：名前を1つずつ、順番に取り出す
  - `features[name]`：その名前の数字を取り出す
  - **内側の [ ]**　取り出した数字を並べて、リストにする。この書き方を「リスト内包表記」という
  - **外側の [ ]**　AIは「何件分もの表」を受け取る決まり。1件だけでも、表の形にする
- **86行目**　AIに見せて、集中している確率を取り出す。
  - `predict_proba`：predict＝予想する、proba＝確率（probability）
  - `[0]`：1件目の結果
  - `[1]`：2つ目の数字。並びは [休憩の確率, 集中の確率]
- **87行目**　0〜1の確率を、0〜100の点数にする。
  - `*`：かけ算
  - `round(数)`：整数に丸める
- **88行目**　36行目で作った関数を呼んで、ログに残す。
- **89行目**　今、どの記録ボタンが押されているかを取り出す。
  - `.get("mode")`：[ ] と似ているが、なかったときにエラーにならず、None になる
- **90行目**　記録の数を「まだない」にしておく。
- **91行目**　体が見つかっていて、しかも記録ボタンが押されていたら。
  - `and`：「かつ」。両方が「はい」のときだけ「はい」になる
  - `in ["1", "0"]`：「この中のどれかか」を調べる
- **92行目**　学習データに1件足して、全部で何件になったかを受け取る。
  - `int(mode)`：文字の "1" を、数の 1 に変える
- **94行目**　結果をJSONの形にして、ブラウザへ返しはじめる。
- **95行目**　体が見つかったか。
- **96行目**　6つの数字。
- **97行目**　記録の数。
- **98行目**　点数。
- **99行目**　辞書と、jsonify のかっこを閉じる。
- **102行目**　このファイルを直接動かしたときだけ、下を実行する。
  - `==`：「同じか」を調べる記号。= は「入れる」
  - `"__main__"`：直接動かしたとき、`__name__` に入っている文字
- **103行目**　サーバーを動かしはじめる。
  - `host="0.0.0.0"`：同じWi-Fiの、ほかの機械（Chromebook）からも開けるようにする
  - `port=5000`：入口の番号。URLの :5000 のところ
  - `debug=True`：保存すると自動で動き直す、作っている間だけの設定。ほかの人も使うWi-Fiでは False にする

**自分の言葉で：** `predict` は 0 か 1 しか返さない。facaiでは、なぜ `predict_proba` を使っている？

<details><summary>答え</summary>

0と1だけだと、グラフは上と下を行き来するだけになる。確率なら55点のような途中が出るので、集中が下がっていく様子が曲線で見える。

</details>

**同じ考えの情オリの問題：** [ジェットコースター](https://atcoder.jp/contests/joi2027yo1b/tasks/joi2027_yo1b_c)（JOI 2026/2027 一次予選 第2回・問題3）。91行目と同じ「かつ」の問題。「乗りたい」かつ「身長が決まりの中」の人を数える。今年の第2回の問題3。

<details><summary>ヒント</summary>

1. 数える変数を0で用意して、条件に合ったら1足す。
2. 1行に数と文字がまざっている。`input().split()` で2つに分けて、数のほうだけ `int` にする。
3. 「L以上R以下」は、2つの条件を and でつなぐ。

</details>


---

## index.html ― 画面（Chromebookで動く）

<a name="day9"></a>

### 9回目　画面の骨組み

index.html の 1〜7、113〜138、298〜299行目。HTMLは、画面に何を置くかを「タグ」で書いたもの。`<名前>` で始まり `</名前>` で終わる箱を、箱の中に入れていく。

```html
<!DOCTYPE html>
<html lang="ja">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Focus</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>

</head>
<body>

    <div class="sidebar">
        <div>
            <span class="score none" id="score">--</span><span class="unit">%</span>
        </div>
        <div class="state" id="state">カメラを待っています</div>

        <video id="camera" autoplay playsinline></video>
        <canvas id="capture" style="display:none;"></canvas>

        <div class="controls">
            <button id="btn-focus" onclick="setMode('1')">集中を記録</button>
            <button id="btn-rest" onclick="setMode('0')">休憩を記録</button>
            <button id="btn-stop" onclick="setMode(null)">停止</button>
            <div class="meta">記録数 <span id="count">0</span></div>
        </div>
    </div>

    <div class="main">
        <div class="chart-title">集中曲線</div>
        <div class="chart-wrap">
            <canvas id="chart"></canvas>
        </div>
    </div>

</body>
</html>
```

- **1行目**　「これはHTMLの文書です」と、いちばん初めに知らせる。
- **2行目**　ここからページ全体。
  - `< >`：タグ。箱の始まりを表す
  - `lang="ja"`：「日本語のページ」という印。タグに付ける説明を、属性という
- **3行目**　画面には出ない、ページの設定を書く箱。
- **4行目**　文字の種類をUTF-8にする。これがないと、日本語が文字化けすることがある。
- **5行目**　画面の幅を、使っている機械の幅に合わせる。
- **6行目**　ブラウザのタブに出る名前。
  - `</title>`：/ が付くと「ここで終わり」
- **7行目**　グラフを描く道具 Chart.js を、インターネットから借りる。
  - `script`：JavaScript（画面を動かす言語）を入れる箱
  - `src`：source（もと）。どこから持ってくるか
  - `@4`：バージョン4を使う
  - **気をつけること**　インターネットが切れていると、グラフは出ない
- **113行目**　設定の箱は、ここまで。
- **114行目**　ここから、画面に見える部分。
- **116行目**　左側の列になる箱。
  - `div`：意味を持たない箱。まとめるために使う
  - `class="sidebar"`：見た目を付けるときの名札
- **117行目**　点数と%を、まとめる箱。
- **118行目**　点数の数字と、%の文字。
  - `span`：文の中の一部を囲む箱。改行しない
  - `class="score none"`：名札を2つ付けている。空白で区切る
  - `id="score"`：この画面に1つだけの名前。JavaScriptが探すときに使う
  - `--`：まだ点数がないときの表示
- **119行目**　箱を閉じる。
- **120行目**　今の状態を、言葉で出す場所。
- **122行目**　カメラの映像を映す場所。
  - `autoplay`：自動で再生する
  - `playsinline`：全画面にせず、その場で再生する
- **123行目**　写真を写し取るための、見えない紙。
  - `canvas`：絵を描ける紙
  - `style="display:none;"`：画面には出さない
- **125行目**　ボタンをまとめる箱。
- **126行目**　押すと「集中」の記録を始めるボタン。
  - `onclick="…"`：押されたときに動かすJavaScript
  - `setMode('1')`：「集中」の印の1を渡す。外側が " なので、中では ' を使う
- **127行目**　押すと「休憩」の記録を始めるボタン。0を渡す。
- **128行目**　押すと記録をやめるボタン。
  - `null`：「何もない」。Pythonの None にあたる
- **129行目**　記録した数を出す場所。数の部分だけ id を付けて、書きかえられるようにしてある。
- **130〜131行目**　箱を2つ閉じる。左の列は、ここまで。
- **133行目**　右側の、グラフの列。
- **134行目**　グラフの題名。
- **135行目**　グラフの大きさを決める箱。
- **136行目**　グラフを描く紙。
- **137〜138行目**　箱を2つ閉じる。右の列は、ここまで。
- **298行目**　見える部分は、ここまで。
- **299行目**　ページ全体は、ここまで。

**自分の言葉で：** 118行目の `id="score"` は、だれが、何のために使う？ class とはどうちがう？

<details><summary>答え</summary>

JavaScriptが「点数を書く場所」を見つけるために使う（238行目）。id は画面に1つだけ。class は見た目を付ける名札で、同じものを何個付けてもいい。

</details>

<a name="day10"></a>

### 10回目　見た目（1）左右の列と、点数の色

index.html の 8〜47行目。CSSは「どれを」「どう見せるか」の表。暗記しなくていい回。「これはどこの見た目か」が分かれば十分。

```css
<style>
    * { margin: 0; padding: 0; box-sizing: border-box; }

    html, body { height: 100%; overflow: hidden; }

    body {
        font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
        background: #fafafa;
        color: #1d1d1f;
        display: grid;
        grid-template-columns: 340px 1fr;
    }

    .sidebar {
        background: #ffffff;
        border-right: 1px solid #f0f0f0;
        padding: 40px 32px;
        display: flex;
        flex-direction: column;
    }

    .main {
        padding: 40px 48px;
        display: flex;
        flex-direction: column;
        min-width: 0;
    }

    .score {
        font-size: 96px;
        font-weight: 200;
        line-height: 1;
        letter-spacing: -0.04em;
        transition: color 0.8s ease;
    }

    .score.high { color: #0071e3; }
    .score.mid  { color: #ff9500; }
    .score.low  { color: #ff3b30; }
    .score.none { color: #d2d2d7; }
```

- **8行目**　ここからCSS。
- **9行目**　全部の部品の、最初から付いているすき間をなくす。
  - `*`：全部
  - `{ }`：中に「何: どうする;」を並べる
  - `margin / padding`：外側のすき間／内側のすき間
  - `box-sizing: border-box`：幅の中に、内側のすき間と線もふくめて数える
- **11行目**　画面の高さいっぱいに広げて、スクロールをなくす。
  - `html, body`：「,」で区切ると、両方に付く
  - `overflow: hidden`：はみ出した分は見せない
- **13行目**　画面全体の見た目。
- **14行目**　文字の形。左から順に見て、あるものを使う。
  - `-apple-system`：Macの標準の文字
  - `sans-serif`：どれもないときは、飾りのない文字
- **15行目**　背景の色。ほとんど白の灰色。
  - `#fafafa`：色の番号。赤・緑・青の強さを2けたずつ、00〜ff で書く
- **16行目**　文字の色。ほとんど黒。
- **17行目**　中の部品を、ます目に並べる。
- **18行目**　左の列は340px、右の列は残り全部。
  - `px`：画面の点の数
  - `1fr`：余った幅の「1つ分」。1つしかないので、全部になる
- **19行目**　ここまで。
- **21行目**　左の列の見た目。
  - `.sidebar`：点（.）は「この名札（class）が付いたもの」
- **22〜26行目**　白い背景に、右側へ細い灰色の線。中の部品は、縦に1列に並べる。
  - `1px solid #f0f0f0`：太さ1px、実線、うすい灰色
  - `padding: 40px 32px`：内側のすき間。上下が40、左右が32
  - `display: flex`：中の部品を1列に並べる
  - `flex-direction: column`：並べる向きは縦
- **27行目**　ここまで。
- **29行目**　右の列の見た目。
- **30〜33行目**　すき間を取り、縦に並べる。
  - `min-width: 0`：グラフが大きくなりすぎて、列からはみ出すのを防ぐ
- **34行目**　ここまで。
- **36行目**　点数の数字の見た目。
- **37〜41行目**　とても大きく、とても細い文字。色が変わるときは、ゆっくり変える。
  - `font-size: 96px`：文字の大きさ
  - `font-weight: 200`：文字の太さ。ふつうは400
  - `line-height: 1`：行の高さを、文字の大きさと同じにする
  - `letter-spacing: -0.04em`：文字のあいだを少しつめる。em は「文字の大きさを1とした長さ」
  - `transition: color 0.8s ease`：0.8秒かけて、色を変える
- **42行目**　ここまで。
- **44〜47行目**　点数の名札（high・mid・low・none）ごとの色。青・オレンジ・赤・うすい灰色。
  - `.score.high`：score と high の、名札が2つとも付いたもの

**自分の言葉で：** 点数が30点のとき、数字は何色になる？ どの行で決まる？

<details><summary>答え</summary>

赤。242行目のJavaScriptが、40点より低いときに low の名札を付ける。すると、46行目の色になる。

</details>

<a name="day11"></a>

### 11回目　見た目（2）カメラとボタン

index.html の 49〜112行目。残りの部品の見た目。これも暗記しなくていい回。「押したボタンが青くなるしくみ」だけ、よく見ておく。

```css
    .unit {
        font-size: 28px;
        font-weight: 300;
        color: #86868b;
        margin-left: 2px;
    }

    .state {
        font-size: 17px;
        color: #86868b;
        margin-top: 12px;
    }

    video {
        width: 100%;
        border-radius: 12px;
        margin-top: 32px;
        background: #f5f5f7;
        display: block;
    }

    .controls {
        margin-top: auto;
        display: flex;
        flex-direction: column;
        gap: 8px;
    }

    button {
        font-family: inherit;
        font-size: 14px;
        padding: 11px;
        border: none;
        border-radius: 10px;
        background: #f5f5f7;
        color: #1d1d1f;
        cursor: pointer;
        transition: background 0.2s;
    }

    button:hover { background: #e8e8ed; }
    button.active { background: #0071e3; color: white; }

    .meta {
        margin-top: 16px;
        font-size: 12px;
        color: #86868b;
        text-align: center;
    }

    .chart-title {
        font-size: 13px;
        color: #86868b;
        letter-spacing: 0.02em;
        text-transform: uppercase;
        margin-bottom: 20px;
    }

    .chart-wrap {
        flex: 1;
        min-height: 0;
        position: relative;
    }
</style>
```

- **49〜54行目**　%の文字。数字より小さく、灰色。
- **56〜60行目**　状態の言葉。「集中しています」などが出るところ。
  - `margin-top: 12px`：上に12pxのすき間
- **62〜68行目**　カメラの映像。
  - `video {`：点（.）がないので、「videoタグのもの全部」
  - `width: 100%`：列の幅いっぱい
  - `border-radius: 12px`：角を丸くする
  - `background`：映像が来るまで見えている色
  - `display: block`：1行をひとりじめする箱にする
- **70〜75行目**　ボタンを縦に並べて、列のいちばん下に置く。
  - `margin-top: auto`：上のすき間を自動で広げる。だから、ボタンが下に押しやられる
  - `gap: 8px`：ボタンどうしの間
- **77〜87行目**　ボタンの、ふだんの見た目。枠なし、角丸、うすい灰色。
  - `font-family: inherit`：文字の形を、まわりと同じにする。inherit＝受けつぐ
  - `cursor: pointer`：マウスを乗せると、指の形になる
- **89行目**　マウスを乗せている間は、少し濃い灰色。
  - `:hover`：「マウスが上にあるとき」
- **90行目**　選ばれているボタンは、青地に白い文字。
  - `button.active`：active の名札が付いたボタン。名札は221行目で付け外しする
- **92〜97行目**　「記録数」の見た目。小さく、灰色で、まん中にそろえる。
- **99〜105行目**　「集中曲線」という題名の見た目。
  - `text-transform: uppercase`：英語の小文字を大文字で見せる。日本語には何も起きない
- **107〜111行目**　グラフの箱。余った高さを全部使う。
  - `flex: 1`：余った分を全部もらう
  - `min-height: 0`：中のグラフに合わせて、大きくなりすぎないようにする
  - `position: relative`：グラフが、この箱の大きさに合わせられるようにする
- **112行目**　CSSは、ここまで。

**自分の言葉で：** 「集中を記録」を押すと、ボタンが青くなる。色を決めているのは何行目？ 名札を付けているのは何行目？

<details><summary>答え</summary>

色は90行目の `button.active`。名札を付けたり外したりするのは、221行目の `classList.toggle`。見た目はCSS、動きはJavaScript、と仕事を分けている。

</details>

<a name="day12"></a>

### 12回目　覚えておく変数と、カメラ

index.html の 140〜156行目。ここからJavaScript。画面が覚えておく値を用意して、カメラを使う許可をもらう。

```javascript
<script>
    let currentMode = null;
    let time = 0;
    let recentScores = [];
    let lowStreak = 0;
    let alerted = false;
    const WINDOW_SIZE = 10;
    const ALERT_THRESHOLD = 40;
    const ALERT_STREAK = 15;

    navigator.mediaDevices.getUserMedia({ video: true })
        .then(function(stream) {
            document.getElementById("camera").srcObject = stream;
        })
        .catch(function(error) {
            document.getElementById("state").textContent = "カメラを使えません";
        });
```

- **140行目**　ここからJavaScript。
- **141行目**　今の記録の種類。はじめは「なし」。
  - `let`：変数を作る。あとで中身を変えられる
  - `;`：文の終わり
- **142行目**　グラフの横の位置（秒）。
- **143行目**　最近の点数を入れる、空のリスト。JavaScriptでは「配列」という。
- **144行目**　低い点が、何回続いているか。
- **145行目**　もう音を鳴らしたか。
  - `false`：「いいえ」。Pythonの False とちがって、小文字で書く
- **146行目**　平均に使う点数の数。
  - `const`：あとで変えない値を作る
- **147行目**　これより低いと「低い点」とみなす境目。
- **148行目**　低い点が何回続いたら鳴らすか。2秒ごとなので、15回で30秒。
- **150行目**　ブラウザに「カメラを使わせてください」と頼む。
  - `navigator.mediaDevices`：ブラウザが持っている、カメラやマイクの窓口
  - `{ video: true }`：映像だけほしい。音はいらない
  - **前につまずいたところ**　Chromeは、http:// のページにはカメラを使わせない。だから chrome://flags に、このページの住所を登録した
- **151行目**　許可されたら、この中を動かす。
  - `.then( )`：「終わったら、次にこれをして」
  - `function(stream) {`：名前のない関数。stream に、カメラの映像の流れが入る
- **152行目**　122行目の video に、カメラの映像を流しこむ。
  - `document`：このページ全体
  - `getElementById("camera")`：id が camera のものを探す
  - `.srcObject`：何を映すか
- **153行目**　許可されたときの中身は、ここまで。
- **154行目**　だめだったときは、この中を動かす。
  - `.catch( )`：失敗を受け止める
- **155行目**　状態の場所に「カメラを使えません」と書く。
  - `.textContent`：中の文字
- **156行目**　ここまで。

**自分の言葉で：** なぜ `.then` が必要？ `getUserMedia` のすぐ次の行で、映像を使ってはいけない？

<details><summary>答え</summary>

「許可しますか？」に人が答えるまで、時間がかかるから。JavaScriptは待たずに次の行へ進むので、まだ映像がない。だから「終わったらこれをして」と、`.then` にあずけておく。

</details>

<a name="day13"></a>

### 13回目　グラフを作る

index.html の 158〜187行目。Chart.js に「線のグラフを、この紙に、この設定で」と頼む。設定は、辞書の中に辞書が入った形。暗記しなくていい回。

```javascript
const chart = new Chart(document.getElementById("chart"), {
    type: "line",
    data: {
        labels: [],
        datasets: [{
            data: [],
            borderColor: "#0071e3",
            backgroundColor: "rgba(0, 113, 227, 0.06)",
            borderWidth: 2,
            pointRadius: 0,
            fill: true,
            tension: 0.4
        }]
    },
    options: {
        animation: false,
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
            y: {
                min: 0,
                max: 100,
                grid: { color: "#f0f0f0", drawBorder: false },
                ticks: { color: "#c7c7cc", stepSize: 25 }
            },
            x: { display: false }
        }
    }
});
```

- **158行目**　136行目の紙に描くグラフを作って、chart と名付ける。
  - `new Chart(どこに, 設定)`：設計図の Chart から、本物を1つ作る
- **159行目**　種類は、線のグラフ。
- **160行目**　描くデータ。
- **161行目**　横の目もり。はじめは空。
- **162行目**　線のリスト。今は1本だけ。
- **163行目**　線の高さ（点数）。はじめは空。
- **164行目**　線の色。青。
- **165行目**　線の下をぬる色。
  - `rgba(赤, 緑, 青, 濃さ)`：164行目と同じ青。濃さが0.06なので、とてもうすい
- **166行目**　線の太さ。
- **167行目**　点の丸は、かかない。
- **168行目**　線の下をぬる。
- **169行目**　線のなめらかさ。0だと、かくかくした折れ線になる。
- **170〜171行目**　線とデータの設定は、ここまで。
- **172行目**　見せ方の設定。
- **173行目**　動きをなくす。2秒ごとに描き直すので、動くと見づらい。
- **174行目**　箱の大きさに合わせる。
- **175行目**　縦と横の割合を固定しない。箱いっぱいに広げる。
- **176行目**　線の名前の札（凡例）を出さない。線が1本だけだから。
- **177行目**　目もりの設定。
- **178行目**　縦の目もり。
- **179〜180行目**　いちばん下は0、いちばん上は100。
- **181行目**　横に引く線を、うすい灰色にする。
  - `drawBorder: false`：縦軸の線を消すつもりの設定。バージョン3までの名前なので、今の4では効いていない
- **182行目**　数字の色はうすい灰色。25ごとに書く。
- **183行目**　縦の目もりは、ここまで。
- **184行目**　横の目もりは出さない。
- **185〜187行目**　開いた { と ( を、全部閉じる。

**自分の言葉で：** `min: 0` と `max: 100` を消すと、グラフはどうなる？

<details><summary>答え</summary>

データに合わせて、目もりが自動で変わる。70〜75点しかないときは、その間だけが大きく映り、小さな変化が大げさに見える。0〜100に固定すると、いつも同じものさしで見られる。

</details>

<a name="day14"></a>

### 14回目　音と、鳴らす条件

index.html の 189〜217行目。前半は、音を自分で作る beep。後半は、「低い点が30秒続いたら、1回だけ鳴らす」を決める checkAlert。大事なのは後半。

```javascript
function beep() {
    const audioCtx = new AudioContext();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();

    osc.type = "sine";
    osc.frequency.value = 660;
    gain.gain.setValueAtTime(0.0001, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.15, audioCtx.currentTime + 0.05);
    gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + 0.6);

    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + 0.6);
}

function checkAlert(score) {
    if (score < ALERT_THRESHOLD) {
        lowStreak = lowStreak + 1;
        if (lowStreak >= ALERT_STREAK && !alerted) {
            beep();
            alerted = true;
        }
    } else {
        lowStreak = 0;
        alerted = false;
    }
}
```

- **189行目**　短い音を鳴らす関数を作る。
  - `function`：Pythonの def と同じ。中身は、字下げではなく { } で囲む
- **190行目**　音を作る場所を用意する。
- **191行目**　音の波を作る機械（発振器）を作る。
- **192行目**　音の大きさを変える、つまみを作る。
- **194行目**　波の形をサイン波にする。いちばんやわらかい音。
- **195行目**　1秒に660回ふるえる音。だいたい「ミ」。
- **196行目**　はじめの音量を、ほとんど0にする。
  - `currentTime`：今の時刻（秒）
  - **0 にしない理由**　次の行の変え方は「何倍」で変わるので、0からは始められない
- **197行目**　0.05秒かけて、音量を0.15まで上げる。
  - `exponentialRamp…`：同じ倍率で少しずつ変える方法。耳に自然に聞こえる
- **198行目**　0.6秒の時点までに、音量をほとんど0まで下げる。
- **200行目**　波を作る機械を、つまみにつなぐ。
- **201行目**　つまみを、スピーカーにつなぐ。
  - `destination`：行き先
- **202行目**　鳴らしはじめる。
- **203行目**　0.6秒後に止める。
- **204行目**　関数はここまで。
- **206行目**　音を鳴らすかどうかを決める関数を作る。
- **207行目**　もし、点数が40より低ければ。
  - `if ( ) {`：JavaScriptの if は、条件を ( ) で、中身を { } で囲む
- **208行目**　続いた回数を、1増やす。
- **209行目**　もし15回以上続いていて、しかも、まだ鳴らしていなければ。
  - `&&`：「かつ」。Pythonの and
  - `!alerted`：「alerted ではない」。! は、はいといいえを反対にする
- **210行目**　音を鳴らす。
- **211行目**　「もう鳴らした」という印を付ける。
- **212行目**　ここまで。
- **213行目**　40点以上なら。
- **214行目**　続いた回数を、0に戻す。
- **215行目**　印も外す。次に下がったときに、また鳴らせる。
- **216〜217行目**　ここまで。

**自分の言葉で：** もし `alerted` がなかったら、低い点が60秒（30回）続いたとき、音は何回鳴る？

<details><summary>答え</summary>

16回。15回目から30回目まで、2秒ごとに毎回鳴ってしまう。alerted があるので、1回だけですむ。

</details>

**同じ考えの情オリの問題：** [点数](https://atcoder.jp/contests/joi2023yo1b/tasks/joi2023_yo1b_d)（JOI 2022/2023 一次予選 第2回・問題4）。「足していって、条件に合ったら0に戻す」。214行目と同じ形。

<details><summary>ヒント</summary>

1. 点数の変数を0で始めて、A を1つずつ足す。
2. 足したあとで、B の中に同じ数があるかを調べる。Pythonなら `in` で調べられる。
3. 調べるのは、足した「あと」。順番を逆にすると、答えが変わる。

</details>

<a name="day15"></a>

### 15回目　ボタンの切りかえと、直近10回の平均

index.html の 219〜235行目。1回だけの判定は、ぶれが大きい。最近10回（20秒分）の平均にすると、首をのばした一瞬などはうもれて、続いている変化だけが残る。

```javascript
function setMode(mode) {
    currentMode = mode;
    document.getElementById("btn-focus").classList.toggle("active", mode === "1");
    document.getElementById("btn-rest").classList.toggle("active", mode === "0");
}

function smooth(newScore) {
    recentScores.push(newScore);
    if (recentScores.length > WINDOW_SIZE) {
        recentScores.shift();
    }
    let total = 0;
    for (let i = 0; i < recentScores.length; i++) {
        total = total + recentScores[i];
    }
    return Math.round(total / recentScores.length);
}
```

- **219行目**　記録の種類を切りかえる関数。126〜128行目のボタンが呼ぶ。
- **220行目**　今の種類を覚えておく。
- **221行目**　「集中」が選ばれていれば active の名札を付け、ちがえば外す。
  - `classList`：そのボタンに付いている、名札のリスト
  - `.toggle(名札, 条件)`：条件が「はい」なら付ける、「いいえ」なら外す
  - `===`：「値も種類も同じか」を調べる。JavaScriptでは、== より === が安全
- **222行目**　「休憩」のボタンも、同じようにする。
- **223行目**　ここまで。
- **225行目**　新しい点数を受け取って、最近10回の平均を返す関数。
  - `smooth`：なめらかにする
- **226行目**　リストの最後に、新しい点数を足す。
  - `.push( )`：Pythonの append
- **227行目**　もし、10個より多くなったら。
  - `.length`：入っている数。Pythonの len
- **228行目**　いちばん古い（先頭の）点数を捨てる。
  - `.shift()`：Pythonの pop(0)
- **229行目**　ここまで。
- **230行目**　合計を入れる変数を、0で用意する。
- **231行目**　i を0から1つずつ増やしながら、全部の点数を見る。
  - `let i = 0`：はじめは0
  - `i < recentScores.length`：この間は続ける
  - `i++`：1回ごとに、i を1増やす
- **232行目**　i 番目の点数を、合計に足す。
- **233行目**　ここまで。
- **234行目**　合計を個数で割って平均にし、整数に丸めて返す。
  - `Math.round( )`：四捨五入
- **235行目**　ここまで。

**自分の言葉で：** 点数が 10、20、90 の順に届いた。smooth は、それぞれ何を返す？

<details><summary>答え</summary>

10、15、40。1回目は 10÷1、2回目は 30÷2、3回目は 120÷3。10個たまるまでは、今ある分だけで平均する。

</details>

<a name="day16"></a>

### 16回目　数字・色・言葉を書きかえる

index.html の 237〜251行目。点数を1つ受け取って、数字と、色と、言葉の3つを書きかえる。

```javascript
function render(score) {
    const scoreEl = document.getElementById("score");
    const stateEl = document.getElementById("state");

    scoreEl.textContent = score;
    scoreEl.className = "score " + (score >= 70 ? "high" : score >= 40 ? "mid" : "low");

    if (score >= 70) {
        stateEl.textContent = "集中しています";
    } else if (score >= 40) {
        stateEl.textContent = "集中が下がっています";
    } else {
        stateEl.textContent = "休憩中";
    }
}
```

- **237行目**　点数を画面に出す関数。
  - `render`：描き出す
- **238行目**　点数の場所を探して、scoreEl と呼ぶ。
  - `El`：element（部品）の略
- **239行目**　状態の言葉の場所を探して、stateEl と呼ぶ。
- **241行目**　点数の数字を書きかえる。
- **242行目**　点数に合わせて名札を付けかえる。すると、CSSの色が変わる。
  - `.className`：付いている名札を、まるごと書きかえる
  - **条件 ? A : B**　条件が「はい」ならA、「いいえ」ならB。1行で書ける if
  - **読み方**　70以上なら high。そうでなくて40以上なら mid。それ以外は low
- **244行目**　もし70点以上なら。
- **245行目**　「集中しています」と書く。
- **246行目**　そうでなくて、40点以上なら。
  - `else if`：Pythonの elif
- **247行目**　「集中が下がっています」と書く。
- **248行目**　どちらでもなければ。
- **249行目**　「休憩中」と書く。
- **250〜251行目**　ここまで。

**自分の言葉で：** 55点のとき、244〜250行目はどう進む？ 70点ちょうどなら？

<details><summary>答え</summary>

55点は「70以上」が、いいえ →「40以上」が、はい → 「集中が下がっています」。70点ちょうどは、`>=`（以上）なので「集中しています」。`>` だったら、70点はふくまれない。

</details>

<a name="day17"></a>

### 17回目　写真を撮って、送る

index.html の 253〜269行目。今の映像を見えない紙に写し取り、文字に変えて、Mac miniに送る。app.py の48〜57行目と、ちょうど反対の作業。

```javascript
function captureAndSend() {
    const video = document.getElementById("camera");
    const canvas = document.getElementById("capture");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const imageData = canvas.toDataURL("image/jpeg", 0.7);

    fetch("/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: imageData, mode: currentMode })
    })
        .then(function(response) {
            return response.json();
        })
```

- **253行目**　1枚撮って、送る関数。
- **254行目**　カメラの映像の場所を探す。
- **255行目**　見えない紙を探す。
- **256〜257行目**　紙の幅と高さを、映像の幅と高さに合わせる。
- **258行目**　紙に描くための、ペンを用意する。
  - `"2d"`：平面の絵を描く、という指定
- **259行目**　今の映像を、紙いっぱいに写し取る。ここで「写真」になる。
  - `0, 0`：左上のすみから
- **260行目**　紙の絵を、文字に変える。
  - `"image/jpeg"`：JPEG（小さくした写真）の形で
  - `0.7`：画質。1に近いほど、きれいで大きい
  - `toDataURL`：`data:image/jpeg;base64,…` という文字にする
- **262行目**　サーバーの /analyze に送る。
  - `fetch`：送って、返事をもらう道具
- **263行目**　送り方はPOST。app.py の48行目とそろえる。
- **264行目**　「中身はJSONです」という札を付ける。
- **265行目**　写真と記録の種類を、JSONの文字にして入れる。
  - `JSON.stringify( )`：文字にする。Pythonの json.dumps
- **266行目**　送るものの設定は、ここまで。
- **267行目**　返事が来たら、この中を動かす。
- **268行目**　返事のJSONを読んで、次の .then に渡す。
- **269行目**　ここまで。

**自分の言葉で：** カメラの準備ができる前に、この関数が動いたら、何が起きる？ どうすれば防げる？

<details><summary>答え</summary>

映像の幅が0なので、中身のない写真（`data:,` という文字だけ）が送られる。すると、サーバーの55行目でエラーになる。防ぐには「`video.videoWidth` が0の間は、送らずに終わる」という if を入れる。どの行の下に入れる？ これは、あなたが自分で直す最初の不具合。

</details>

**同じ考えの情オリの問題：** [ペア](https://atcoder.jp/contests/joi2027yo1b/tasks/joi2027_yo1b_d)（JOI 2026/2027 一次予選 第2回・問題4）。写真は、縦と横に並んだます目。ます目を1つずつ全部見るのが、今年の第2回の問題4。

<details><summary>ヒント</summary>

1. 縦の番号 i と横の番号 j の、2重の for で、全部のますを見る。
2. 1組を2回数えないように、「右どなり」と「下どなり」だけを見る。
3. 右はしのますには、右どなりがない。番号がはみ出さないか、先に確かめる。

</details>

<a name="day18"></a>

### 18回目　返事を受け取って、曲線を描く

index.html の 270〜297行目。返ってきた点数を平均して、数字・音・グラフに渡す。最後の行で、これを2秒ごとにくり返す。

```javascript
            .then(function(data) {
                if (data.detected) {
                    const smoothed = smooth(data.score);
                    render(smoothed);
                    checkAlert(smoothed);

                    chart.data.labels.push(time);
                    chart.data.datasets[0].data.push(smoothed);
                    if (chart.data.labels.length > 120) {
                        chart.data.labels.shift();
                        chart.data.datasets[0].data.shift();
                    }
                    chart.update();
                    time = time + 2;
                } else {
                    document.getElementById("score").className = "score none";
                    document.getElementById("score").textContent = "--";
                    document.getElementById("state").textContent = "あなたが見えません";
                }

                if (data.count !== null) {
                    document.getElementById("count").textContent = data.count;
                }
            });
    }

    setInterval(captureAndSend, 2000);
</script>
```

- **270行目**　JSONを読み終わったら、この中を動かす。
  - `data`：app.py の94〜99行目が返した中身が入る
- **271行目**　もし、体が見つかっていたら。
  - `data.detected`：Pythonの `data["detected"]` と同じ意味
- **272行目**　最近10回の平均にする。
- **273行目**　画面に出す。
- **274行目**　音を鳴らすかを決める。
- **276行目**　グラフの横に、今の秒を足す。
- **277行目**　グラフの線に、点数を足す。
  - `datasets[0]`：1本目の線
- **278行目**　もし、120個（240秒＝4分）をこえたら。
- **279〜280行目**　いちばん古い秒と点数を捨てる。
- **281行目**　ここまで。
- **282行目**　グラフを描き直す。
- **283行目**　次のために、2秒進める。
- **284行目**　体が見つからなかったら。
- **285行目**　数字の色を、灰色にする。
- **286行目**　数字を「--」にする。
- **287行目**　「あなたが見えません」と書く。
- **288行目**　ここまで。
- **290行目**　もし、記録の数が返ってきていたら。
  - `!==`：「同じではない」
- **291行目**　記録数を書きかえる。
- **292〜294行目**　開いた { と ( を、全部閉じる。
- **296行目**　2秒ごとに、「撮って送る」をくり返す。
  - `setInterval(関数, 間隔)`：決めた間隔で、くり返し動かす
  - `2000`：2000ミリ秒＝2秒
  - **captureAndSend に ( ) がない**　「今動かす」のではなく、「この関数を渡す」から
- **297行目**　JavaScriptは、ここまで。

**自分の言葉で：** 体が見えない間、グラフの線はどうなる？ 272〜283行目と、284〜288行目を見くらべよう。

<details><summary>答え</summary>

点が足されないので、グラフは止まる。time も進まない。だから、席を外した時間は、グラフの上では「なかったこと」になる。それでいいか、席を外したことも分かるほうがいいか。考えてみよう。

</details>


---

## train.py ― AIに学ばせる

<a name="day19"></a>

### 19回目　データを「問題」と「答え」に分ける

train.py の 1〜20行目。集めた記録から、6つの数字（問題＝X）と、集中か休憩か（答え＝y）の、2つのリストを作る。

```python
import json
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

FEATURE_NAMES = ["nose_x", "nose_y", "shoulder_x", "shoulder_y", "head_drop", "head_forward"]

with open("training_data.json", "r") as f:
    records = json.load(f)

X = []
y = []

for record in records:
    features = record["features"]
    X.append([features[name] for name in FEATURE_NAMES])
    y.append(record["label"])

print("データ件数:", len(X))
```

- **1行目**　データを読む道具箱を借りる。
- **2行目**　学習したAIを、ファイルにしまう道具箱を借りる。
- **3行目**　たくさんの木で答えを決めるAI（ランダムフォレスト）の設計図を取り出す。
  - `sklearn`：scikit-learn。機械学習の道具箱
  - `.ensemble`：「合奏」という意味の段。何人かで力を合わせるAIが入っている
  - `RandomForestClassifier`：random＝でたらめ、forest＝森、classifier＝分類するもの
- **4行目**　データを、練習用とテスト用に分ける道具を取り出す。
- **5行目**　採点する道具を2つ取り出す。
  - `accuracy_score`：正解率
  - `classification_report`：くわしい成績表
- **7行目**　app.py の15行目と同じ、6つの名前と順番。片方を変えたら、もう片方も変える。
- **9行目**　記録のファイルを、読むために開く。
- **10行目**　全部読んで、リストに戻す。
- **12行目**　問題を入れる、空のリスト。
  - `X`：大文字なのは「表」だから、という習慣
- **13行目**　答えを入れる、空のリスト。
- **15行目**　記録を1件ずつ取り出して、字下げした部分をくり返す。
  - `for A in B:`：B の中身を1つずつ A に入れて、くり返す
- **16行目**　1件の中から、6つの数字の辞書を取り出す。
- **17行目**　6つの数字を決まった順番に並べて、X に1行足す。
  - `[features[name] for name in FEATURE_NAMES]`：app.py の85行目の、内側の [ ] と同じ
- **18行目**　答え（1か0）を、y に足す。
- **20行目**　何件あったかを表示する。
  - `print(A, B)`：間に空白を入れて、並べて表示する

**自分の言葉で：** X の3番目と y の3番目は、どんな関係？ もし y だけ1つずれたら、どうなる？

<details><summary>答え</summary>

同じ1件の「問題」と「答え」の組。y が1つずれると、ちがう写真の答えを教えることになり、でたらめを覚えてしまう。だから同じ for の中で、いっしょに足している。

</details>

**同じ考えの情オリの問題：** [走り幅跳び](https://atcoder.jp/contests/joi2026yo1c/tasks/joi2026_yo1c_d)（JOI 2025/2026 一次予選 第3回・問題4）。15行目の for の中に、17行目の for が入っている（2重のくり返し）。この問題も「人ごと」の中に「1回ごと」がある。

<details><summary>ヒント</summary>

1. まず1人分だけ考える。1行読んで、いちばん大きい数を見つける。
2. それをN人分くり返して、合計に足していく。
3. いちばん大きい数は `max(リスト)` で出せる。慣れたら、max を使わずに for と if でも書いてみよう。

</details>

<a name="day20"></a>

### 20回目　練習用とテスト用に分ける

train.py の 22〜24行目。練習に使った問題でテストすると、丸暗記でも満点になる。だから2割をかくしておく。3行だけの回。その代わり、この研究でいちばん大事な弱点が分かる。

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

- **22行目**　分けた結果の4つを、4つの名前で受け取る。
  - `X_train, y_train`：練習用の問題と答え。train＝訓練
  - `X_test, y_test`：テスト用の問題と答え
  - **返ってくる順番**　X の練習、X のテスト、y の練習、y のテスト。この順と決まっている
- **23行目**　分け方の指定。
  - `test_size=0.2`：2割をテスト用にする
  - `random_state=42`：くじ引きの番号。同じ番号なら、何度やっても同じ分け方になる。42に特別な意味はない
  - `stratify=y`：集中と休憩の割合を、練習とテストで同じにする
- **24行目**　22行目のかっこを閉じる。

**自分の言葉で：** 記録は2秒ごと。となりどうしの2枚は、ほとんど同じ姿勢。それをばらばらに混ぜて分けると、テストはどうなる？

<details><summary>答え</summary>

テストの写真の「2秒前の写真」が、練習用に入ってしまう。調べると、テスト528件のうち93.8%で、2.5秒以内の写真が練習に入っていた。ほとんど見たことのある問題なので、97.7%は本当の実力より高く出ている。録画を1本まるごとかくして測り直すと、約86%だった。

</details>

**同じ考えの情オリの問題：** [じゃんけん](https://atcoder.jp/contests/joi2025yo1b/tasks/joi2025_yo1b_c)（JOI 2024/2025 一次予選 第2回・問題3）。X と y のように、同じ番号どうしを組にして見る問題。

<details><summary>ヒント</summary>

1. i 番目の2人の手を、同じ番号 i で取り出す。
2. 手の組み合わせは4つだけ。だれが勝つか、先に紙に書いてから始める。
3. 数える変数を、2人分用意する。

</details>

<a name="day21"></a>

### 21回目　100本の木に学ばせる

train.py の 26〜33行目。「はい・いいえ」の質問を順にして答えを決める「木」を100本作り、その平均で決める。33行目の1行で、学習が全部終わる。

```python
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)
```

- **26行目**　「たくさんの木」のAIを、作りはじめる。
  - **1本の木**　「head_forward は 0.15 より大きい？」のような質問を順にして、答えを決めるもの
- **27行目**　木を100本作る。
  - `n_estimators`：estimator＝見積もるもの。n は「何個」
- **28行目**　1本の木がする質問は、10段まで。
  - `max_depth`：depth＝深さ。深すぎると、練習問題を丸暗記してしまう（過学習）
- **29行目**　少ないほうの「休憩」を重くあつかって、つり合いを取る。
  - `"balanced"`：集中1,790件、休憩850件の、数の差をうめる
  - **試した結果**　このデータでは、付けても外しても正解率はほとんど同じだった（知らない録画で86.4%と86.5%）
- **30行目**　くじ引きの番号を固定して、何度やっても同じ木ができるようにする。
- **31行目**　かっこを閉じる。
- **33行目**　練習用の問題と答えを見せて、学ばせる。
  - `.fit( )`：「ぴったり合わせる」。質問の順番と数字を、自動で決めてくれる

**自分の言葉で：** 「正解率68%のAIができた」と聞いたら、すごいと思う？ facaiのデータで考えてみよう。

<details><summary>答え</summary>

すごくない。2,640件のうち1,790件が集中なので、何も見ずに「いつも集中」と答えるだけで、約68%当たる。正解率は、「何も考えない答えだと何%か」と必ずくらべる。

</details>

**挑戦：if 1つだけで当てるプログラムを、自分で書く**

あなたの仮説は「集中しているときは、鼻が肩より前に出る」だった。100本の木を使わずに、それだけで決めたら、どれくらい当たる？ 新しいファイル `rule.py` に、10行くらいで書ける。

1. `training_data.json` を読んで、リストにする。train.py の9〜10行目と同じ形。
2. 当たった数を入れる変数を、0で用意する。
3. 記録を1件ずつ見る。前かがみ度が0.1より大きければ1、そうでなければ0と予想する。
4. 予想が `label` と同じなら、当たった数に1足す。
5. 最後に、当たった数と、全部の件数で割った%を表示する。

前かがみ度は、1件の中の `features` の中の `head_forward`。書けたら、境目の0.1を0.05や0.15に変えて、くらべてみよう。

<details><summary>答え合わせ</summary>

あなたのファイル（2,647件）なら、当たりは2,460件で92.9%。境目が0.05だと91.1%、0.15だと85.1%。テストする録画を見ないで境目を決めても92.4%で、100本の木（約86%）より高い。あなたの仮説は、それだけ強い手がかりだった。

</details>

<a name="day22"></a>

### 22回目　採点して、しまう

train.py の 35〜46行目。かくしておいた問題を解かせて採点し、学んだAIをファイルにしまう。

```python
y_pred = model.predict(X_test)
print("正解率:", round(accuracy_score(y_test, y_pred) * 100, 1), "%")
print()
print(classification_report(y_test, y_pred, target_names=["休憩", "集中"]))

print("どの特徴量が重要だったか:")
for name, importance in zip(FEATURE_NAMES, model.feature_importances_):
    print(" ", name, ":", round(importance * 100, 1), "%")

joblib.dump(model, "model.joblib")
print()
print("モデルを model.joblib に保存しました")
```

- **35行目**　かくしておいた問題を解かせる。
  - `.predict( )`：予想する。答えは0か1
  - `y_pred`：predicted（予想した）y
- **36行目**　本当の答えと予想をくらべて、正解率を表示する。
  - `accuracy_score(本当, 予想)`：同じだった割合。0〜1
  - `* 100`：%にする
  - `round(数, 1)`：小数第1位までに丸める
- **37行目**　空の行を1つ出す。
- **38行目**　集中と休憩、それぞれの成績表を出す。
  - `precision`：「集中」と言ったうち、本当に集中だった割合（適合率）
  - `recall`：本当に集中だったうち、見つけられた割合（再現率）
  - `target_names`：0と1を、「休憩」「集中」という名前で見せる
- **40行目**　見出しを出す。
- **41行目**　名前と重要度を、1組ずつ取り出してくり返す。
  - `zip(A, B)`：2つのリストを、ファスナーのように1つずつ組にする
  - `feature_importances_`：どの数字をよく使ったか。全部足すと1になる。最後の _ は「学んだあとに決まる値」という印
- **42行目**　名前と重要度（%）を表示する。
- **44行目**　学んだAIを、ファイルにしまう。app.py の14行目が、これを取り出す。
  - `joblib.dump(何を, どこへ)`：しまう。load の反対
- **45行目**　空の行を出す。
- **46行目**　終わったことを知らせる。

**自分の言葉で：** 重要度は head_forward が38.5%で、いちばんだった。これで「集中が切れると後ろにたおれる」と言える？

<details><summary>答え</summary>

重要度だけでは言えない。重要度は「よく使った」というだけで、前か後ろかの向きは教えてくれない。向きは平均で見る。集中は 0.236、休憩は −0.016 なので、集中のときほど前に出ていた。ただし、集中のデータはほぼ1日分だけ。「この日はそうだった」までが、今言えること。

</details>

**同じ考えの情オリの問題：** [ハミング距離](https://atcoder.jp/contests/joi2024yo1a/tasks/joi2024_yo1a_c)（JOI 2023/2024 一次予選 第1回・問題3）。正解率の中身は「同じ番号どうしをくらべて数える」。この問題は「ちがう数」を数える。

<details><summary>ヒント</summary>

1. 2つの文字列の、i 番目どうしをくらべる。
2. 「ちがう」は `!=`。
3. 数える変数を0で始めて、ちがったら1足す。41行目の `zip` も使える。

</details>

**挑戦：録画をまるごとかくすテストを、自分で書く**

21回目の挑戦ができた人向け。時間がかかるので、週末や冬休みに。「知らない録画」での正解率を、自分のプログラムで出してみよう。新しいファイル `test_by_recording.py` に書く。

1. 記録を前から順に見て、録画の番号のリストを作る。前の記録から60秒より長くあいたか、ラベルが変わったら、番号を1増やす。
2. 録画の番号ごとに、その録画だけをテスト用、残りを練習用にして、学習と予想をする。AIの設定は26〜31行目と同じにする。
3. 当たった数を全部足して、全部の件数で割る。

1つ目の考え方は、analyze.py の92〜102行目とそっくり。時刻の読み方は、46行目にある。

<details><summary>答え合わせ</summary>

あなたのファイル（2,647件）なら、録画は15本、正解率は約86.2%になるはず。

</details>


---

## analyze.py ― 記録をふり返る

<a name="day23"></a>

### 23回目　移動平均を計算する

analyze.py の 1〜20行目。前半は準備。後半は、最近10個の平均を順に出す関数。15回目に読んだ JavaScript の smooth と同じ考えを、Pythonで書いたもの。

```python
import json
from datetime import datetime
from collections import defaultdict

LOG_FILE = "session_log.jsonl"
FOCUS_THRESHOLD = 70
SESSION_GAP_MINUTES = 5
INTERVAL_SECONDS = 2
SMOOTH_WINDOW = 10

def moving_average(values, window):
    result = []
    buffer = []
    for value in values:
        buffer.append(value)
        if len(buffer) > window:
            buffer.pop(0)
        result.append(sum(buffer) / len(buffer))
    return result
```

- **1行目**　データを読む道具箱を借りる。
- **2行目**　時刻をあつかう道具を取り出す。
- **3行目**　「はじめから空のリストが入っている辞書」を作る道具を取り出す。
  - `defaultdict`：default＝はじめから決まっている値、dict＝辞書。27回目で使う
- **5行目**　読むファイルの名前。上にまとめておくと、直す場所が1か所ですむ。
- **6行目**　70点以上を「集中」とする境目。
  - `THRESHOLD`：境目（しきい値）
- **7行目**　5分より長くあいたら、別の学習とみなす。
- **8行目**　測定は2秒ごと。
- **9行目**　平均に使う数。index.html の146行目と同じ10個。
- **12行目**　移動平均を計算する関数を作る。
  - `values`：点数のリスト
  - `window`：何個で平均するか。窓の大きさ
- **13行目**　答えを入れるリストを、空で用意する。
- **14行目**　最近の点数だけを入れておく、小さな箱。
- **15行目**　点数を1つずつ取り出して、くり返す。
- **16行目**　箱の最後に足す。
- **17行目**　箱の中が、決めた数より多くなったら。
- **18行目**　いちばん古い（0番の）点数を捨てる。
  - `.pop(0)`：0番を取り出して、リストから消す
- **19行目**　箱の中の平均を、答えに足す。
  - `sum( )`：全部足す
  - `/`：割り算
- **20行目**　平均のリストを返す。

**自分の言葉で：** `moving_average([10, 20, 90], 2)` の答えは？ 紙で計算してみよう。

<details><summary>答え</summary>

`[10.0, 15.0, 55.0]`。3回目は10が捨てられて、20と90の平均になる。

</details>

**同じ考えの情オリの問題：** [最大の和](https://atcoder.jp/contests/joi2007ho/tasks/joi2007ho_a)（JOI 2006/2007 本選・問題1）。「となり合うk個」を1つずつずらして見ていく。移動平均と同じ「すべる窓」。昔の本選の問題1なので、少しむずかしい。

<details><summary>ヒント</summary>

1. まず、最初のk個の合計を出す。
2. 窓を1つずらすとき、全部足し直さなくていい。入ってくる数を足して、出ていく数を引く。
3. 数が全部マイナスのこともある。「今までの最大」を0で始めると、まちがえる。

</details>

<a name="day24"></a>

### 24回目　連続を数える

analyze.py の 23〜35行目。70点以上が何回続いたかを数えて、リストにする。情オリの定番そのもの。何も見ないで書けるようになりたい関数、第1位。

```python
def count_streaks(values):
    streaks = []
    current = 0
    for value in values:
        if value >= FOCUS_THRESHOLD:
            current = current + 1
        else:
            if current > 0:
                streaks.append(current)
            current = 0
    if current > 0:
        streaks.append(current)
    return streaks
```

- **23行目**　連続を数える関数を作る。
  - `streak`：連続
- **24行目**　連続の長さを入れるリスト。
- **25行目**　今、何回続いているか。はじめは0。
- **26行目**　点数を1つずつ見る。
- **27行目**　もし70点以上なら。
  - `>=`：「以上」。70点ちょうどもふくむ
- **28行目**　続いた回数を、1増やす。
- **29行目**　70点より低ければ。
- **30行目**　それまで続いていたなら。
- **31行目**　その長さを、リストに記録する。
- **32行目**　0に戻して、数え直す。
  - **字下げ**　30行目の if の外にある。だから、70点より低いときは、いつも実行される
- **33行目**　最後まで見終わったとき、まだ続いていたなら。
- **34行目**　最後の連続も、忘れずに記録する。
- **35行目**　連続のリストを返す。

**自分の言葉で：** `count_streaks([80, 80, 10, 90, 90, 90])` の答えは？ 33〜34行目がなかったら、どうなる？

<details><summary>答え</summary>

`[2, 3]`。33〜34行目がないと `[2]` だけになり、最後の「3回」が消える。点数が高いまま終わると、記録する31行目まで来ないから。「最後の1つを忘れる」は、情オリでもよくある失敗。

</details>

**同じ考えの情オリの問題：** [最長昇順連続部分列](https://atcoder.jp/contests/joi2020yo1c/tasks/joi2020_yo1c_c)（JOI 2019/2020 一次予選 第3回・問題3）。count_streaks とほとんど同じ形。「70点以上なら」が「前の数以上なら」に変わり、答えは「いちばん長い連続」。

<details><summary>ヒント</summary>

1. 前の数とくらべるので、2番目の数から見はじめる。
2. 続いた長さは1から始める。最初の1個だけでも、長さは1。
3. とぎれたら、0ではなく1に戻す。
4. いちばん長い記録と毎回くらべて、大きいほうを残す。

</details>

<a name="day25"></a>

### 25回目　ログを1行ずつ読む

analyze.py の 38〜56行目。1行に1件ずつ書いてあるファイルを読んで、時刻と点数のリストにする。

```python
entries = []
with open(LOG_FILE, "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        entries.append({
            "time": datetime.fromisoformat(record["time"]),
            "score": record["score"]
        })

entries.sort(key=lambda e: e["time"])
scores = [e["score"] for e in entries]

print("=" * 50)
print("集中度ログ 分析結果")
print("=" * 50)
print()
```

- **38行目**　記録を入れるリスト。
- **39行目**　ログのファイルを、読むために開く。
- **40行目**　ファイルを1行ずつ読む。
  - `for line in f`：ファイルを for に入れると、1行ずつ出てくる
- **41行目**　行の前と後ろの、空白と改行を取る。
  - `.strip()`：はがす
- **42行目**　もし、空の行なら。
  - `not`：「〜でない」。空の文字は「いいえ」のあつかいなので、not を付けると「はい」になる
- **43行目**　この回はとばして、次の行へ進む。
- **44行目**　1行のJSONを、辞書に戻す。
  - `json.loads`：s は string（文字）。文字から戻すのが loads、ファイルから戻すのが load
- **45行目**　使いやすい形の辞書にして、足しはじめる。
- **46行目**　時刻の文字を、計算できる「日時」に戻す。
  - `datetime.fromisoformat( )`：isoformat の反対
- **47行目**　点数は、そのまま。
- **48行目**　辞書と append のかっこを閉じる。
- **50行目**　時刻の早い順に、並べかえる。
  - `.sort( )`：リストを並べかえる
  - `key=`：何をくらべて並べるか
  - `lambda e: e["time"]`：「e を受け取って、その時刻を返す」という、名前のない小さな関数
- **51行目**　点数だけを取り出した、新しいリストを作る。
- **53行目**　= を50個並べた線を出す。
  - `"=" * 50`：文字のかけ算は「くり返し」
- **54行目**　題名を出す。
- **55行目**　もう1本、線を出す。
- **56行目**　空の行を出す。

**自分の言葉で：** なぜ時刻を文字のままにせず、`fromisoformat` で日時に戻す？

<details><summary>答え</summary>

日時にすると、引き算（何秒あいたか・96行目）や、「何時か」の取り出し（70行目の `.hour`）ができるから。文字のままだと、できない。

</details>

<a name="day26"></a>

### 26回目　全体の成績を出す

analyze.py の 58〜66行目。件数から時間を出し、平均と、集中していた割合を計算する。「条件に合うものを数える」練習にちょうどいい。

```python
total_minutes = len(entries) * INTERVAL_SECONDS / 60
focus_count = sum(1 for s in scores if s >= FOCUS_THRESHOLD)

print("■ 全体")
print("  測定回数:", len(entries), "回")
print("  測定時間:", round(total_minutes, 1), "分")
print("  平均集中度:", round(sum(scores) / len(scores), 1), "%")
print("  集中していた割合:", round(focus_count / len(scores) * 100, 1), "%")
print()
```

- **58行目**　件数 × 2秒 ÷ 60 で、何分測ったかを出す。
- **59行目**　70点以上だった回数を数える。
  - `if s >= FOCUS_THRESHOLD`：70点以上のものだけを選ぶ
  - `1 for s in scores`：選んだ1件につき、1を出す
  - `sum( )`：1を全部足す。つまり、個数になる
- **61行目**　見出しを出す。
- **62行目**　測定した回数を出す。
- **63行目**　測定した時間を、小数第1位まで出す。
- **64行目**　平均点を出す。合計 ÷ 個数。
- **65行目**　集中していた割合を出す。70点以上の回数 ÷ 全部の回数 × 100。
- **66行目**　空の行を出す。

**自分の言葉で：** 59行目を、for と if と「1足す」を使って、4行くらいで書き直せる？

<details><summary>答え</summary>

形は「0で始める → 1つずつ見る → 70以上なら1足す」。あなたのログ（3,028件）なら、答えは1,507になるはず。書けたら、チャットに貼って見せてください。

</details>

<a name="day27"></a>

### 27回目　時間帯ごとに分ける

analyze.py の 68〜90行目。点数を「8時の箱」「17時の箱」のように分けて入れ、箱ごとに平均を出す。いちばん高い箱も探す。

```python
by_hour = defaultdict(list)
for entry in entries:
    by_hour[entry["time"].hour].append(entry["score"])

print("■ 時間帯別の平均集中度")
best_hour = None
best_avg = -1
for hour in sorted(by_hour.keys()):
    hour_scores = by_hour[hour]
    avg = sum(hour_scores) / len(hour_scores)
    minutes = len(hour_scores) * INTERVAL_SECONDS / 60
    bar = "#" * int(avg / 5)
    print("  {:2d}時台  {:5.1f}%  {:<20} ({:.0f}分)".format(
        hour, avg, bar, minutes))
    if avg > best_avg and minutes >= 10:
        best_avg = avg
        best_hour = hour
print()

if best_hour is not None:
    print("  → 最も集中できた時間帯:", best_hour, "時台 (",
          round(best_avg, 1), "%)  ※10分以上のデータのみ比較")
print()
```

- **68行目**　「何時か」ごとの箱が、自動で用意される辞書を作る。
  - `defaultdict(list)`：はじめての名前でも、空のリストが入っているあつかいになる
- **69行目**　記録を1つずつ見る。
- **70行目**　その記録の「時」の箱に、点数を足す。
  - `.hour`：日時から「何時」だけを取り出す。0〜23
- **72行目**　見出しを出す。
- **73行目**　いちばん良かった時間帯。まだ「なし」。
- **74行目**　今までの、いちばん高い平均。
  - `-1`：必ず負ける数から始める。平均は0以上なので、最初にくらべた相手は、必ずこれに勝つ
- **75行目**　時間帯を、小さい順に1つずつ見る。
  - `.keys()`：辞書の名前（ここでは「時」）の一覧
  - `sorted( )`：小さい順に並べる
- **76行目**　その時間帯の点数を取り出す。
- **77行目**　平均を出す。
- **78行目**　何分測ったかを出す。
- **79行目**　平均5%につき # を1個並べた、かんたんな棒グラフを作る。
  - `int( )`：小数を切り捨てる
- **80行目**　形をそろえて表示する。{ } に、順番に値が入る。
  - `{:2d}`：整数を、2文字分の幅で
  - `{:5.1f}`：小数第1位まで、5文字分の幅で
  - `{:<20}`：左にそろえて、20文字分の幅で
- **81行目**　{ } に入れる、4つの値。
- **82行目**　今までの最高より高くて、しかも10分以上測っていたら。
- **83行目**　最高の平均を書きかえる。
- **84行目**　その時間帯も、覚えておく。
- **85行目**　空の行を出す。
- **87行目**　いちばんが決まっていたら。
  - `is not None`：「なし、ではない」
- **88〜89行目**　いちばん集中できた時間帯を表示する。
- **90行目**　空の行を出す。

**自分の言葉で：** 10分以上のデータだけをくらべるのは、なぜ？ それでも足りなかったのは、なぜ？

<details><summary>答え</summary>

1分だけの記録だと、たまたま高い点が出ることがあるから。でも、10分でも足りなかった。最後の2分（62件）を足しただけで、17時台の平均は86.9%から74.3%に下がり、いちばんは8時台（82.5%）に変わった。しかも、測ったのは2日だけ。「いちばん集中できる時間」を言うには、何日も測る必要がある。

</details>

**同じ考えの情オリの問題：** [最頻値](https://atcoder.jp/contests/joi2020yo1b/tasks/joi2020_yo1b_c)（JOI 2019/2020 一次予選 第2回・問題3）。番号ごとの箱を用意して、入れていく。70行目と同じ考え。

<details><summary>ヒント</summary>

1. 0が並んだリストを、箱として用意する。
2. 数が v だったら、v 番目の箱に1足す。
3. 番号は0から数えるので、箱を M+1 個作ると楽。
4. 最後に、いちばん大きい箱の中身を出す。

</details>

<a name="day28"></a>

### 28回目　学習のまとまりに切る

analyze.py の 92〜116行目。前の記録から5分より長くあいたら、「ここで一度やめた」とみなして、まとまりを分ける。

```python
sessions = []
current = []
for entry in entries:
    if current:
        gap = (entry["time"] - current[-1]["time"]).total_seconds()
        if gap > SESSION_GAP_MINUTES * 60:
            sessions.append(current)
            current = []
    current.append(entry)
if current:
    sessions.append(current)

print("■ 学習セッション")
for i, session in enumerate(sessions):
    start = session[0]["time"]
    end = session[-1]["time"]
    minutes = len(session) * INTERVAL_SECONDS / 60
    avg = sum(e["score"] for e in session) / len(session)
    print("  {}. {} 〜 {}  {:.0f}分  平均{:.1f}%".format(
        i + 1,
        start.strftime("%m/%d %H:%M"),
        end.strftime("%H:%M"),
        minutes,
        avg))
print()
```

- **92行目**　まとまりを入れるリスト。
- **93行目**　今のまとまり。はじめは空。
- **94行目**　記録を1つずつ見る。
- **95行目**　今のまとまりが、空でなければ。
  - `if current`：空のリストは「いいえ」、1つでも入っていれば「はい」
- **96行目**　1つ前の記録から、何秒あいたかを出す。
  - `current[-1]`：リストの、いちばん最後
  - **日時どうしの引き算**　答えは「間の長さ」になる
  - `.total_seconds()`：その長さを、秒の数にする
- **97行目**　5分（300秒）より長くあいていたら。
- **98行目**　今までのまとまりを、1つ完成させる。
- **99行目**　新しいまとまりを始める。
- **100行目**　今の記録を、今のまとまりに足す。if の外なので、いつも実行される。
- **101〜102行目**　最後のまとまりも、忘れずに足す。33〜34行目と同じ考え。
- **104行目**　見出しを出す。
- **105行目**　まとまりを、番号つきで1つずつ見る。
  - `enumerate( )`：0, 1, 2… の番号を付けてくれる
- **106行目**　最初の記録の時刻。
- **107行目**　最後の記録の時刻。
- **108行目**　何分あったか。
- **109行目**　平均点。
- **110行目**　1行にまとめて表示する。
  - `{:.0f}`：小数なしで表示する
- **111行目**　番号。0から始まるので、1足す。
- **112行目**　始まりの時刻を、01/05 17:30 のような文字にする。
  - `strftime`：日時を、好きな形の文字にする。%m＝月、%d＝日、%H＝時、%M＝分
- **113行目**　終わりの時刻を、17:50 のような文字にする。
- **114行目**　何分か。
- **115行目**　平均点。最後に、かっこを2つ閉じる。
- **116行目**　空の行を出す。

**自分の言葉で：** もし95行目の `if current:` がなかったら、最初の1件で何が起きる？

<details><summary>答え</summary>

current はまだ空なので、96行目の `current[-1]`（最後の1つ）がない。IndexError（番号がはみ出した）で止まる。

</details>

<a name="day29"></a>

### 29回目　集中がどれだけ続いたか

analyze.py の 118〜135行目。24回目の count_streaks と、23回目の moving_average を組み合わせて、「平均で見ると、どれだけ続いたか」を出す。これで全部のコードを読み終わる。

```python
print("■ 集中の持続")
raw_streaks = count_streaks(scores)
smoothed = moving_average(scores, SMOOTH_WINDOW)
smooth_streaks = count_streaks(smoothed)

for label, streaks in [("平滑化なし（生データ）", raw_streaks),
                       ("平滑化あり（20秒平均）", smooth_streaks)]:
    print(" ", label)
    if streaks:
        minutes = [s * INTERVAL_SECONDS / 60 for s in streaks]
        print("    回数:", len(streaks), "回")
        print("    平均:", round(sum(minutes) / len(minutes), 1), "分")
        print("    最長:", round(max(minutes), 1), "分")
    else:
        print("    集中状態が記録されていません")
    print()

print("=" * 50)
```

- **118行目**　見出しを出す。
- **119行目**　生の点数のまま、連続を数える。
  - `raw`：生の。手を加えていない
- **120行目**　点数を、10個の平均でなめらかにする。
- **121行目**　なめらかにしたほうでも、連続を数える。
- **123行目**　2つの結果を、名前とセットで順に見る。
  - `( , )`：タプル。いくつかの値をセットにしたもの
  - `for label, streaks in`：セットの中身を、2つの名前で受け取る
- **124行目**　2つ目のセット。
- **125行目**　名前を表示する。
- **126行目**　連続が、1つでもあれば。
- **127行目**　回数を、分に直したリストを作る。
- **128行目**　何回あったかを出す。
- **129行目**　平均の長さを出す。
- **130行目**　いちばん長かったものを出す。
  - `max( )`：いちばん大きい値
- **131行目**　1つもなければ。
- **132行目**　そのことを知らせる。
- **133行目**　空の行を出す。
- **135行目**　終わりの線を出す。

**自分の言葉で：** 平均の持続時間は、0.7分から2.2分にのびた。「集中力が3倍になった」と言える？

<details><summary>答え</summary>

言えない。人が変わったのではなく、はかり方が変わっただけ。平均を取ると、一瞬の低い点が消えて、とぎれていた連続がつながる。だから「20秒の平均で見ると、平均2.2分続いていた」と、はかり方といっしょに言う。

</details>

**同じ考えの情オリの問題：** [倍数ペア](https://atcoder.jp/contests/joi2027yo1a/tasks/joi2027_yo1a_d)（JOI 2026/2027 一次予選 第1回・問題4）。for の中に、もう1つ for がある（123行目と127行目）。この問題は、2つの数の組を全部ためす。今年の第1回の問題4。

<details><summary>ヒント</summary>

1. 左の番号 i を決めて、右の番号 j は、i の次から最後まで見る。
2. 「倍数か」は、割ったあまりが0かどうか。あまりは `%` で出せる。
3. 「Aᵢ が Aⱼ の倍数」なので、割られるのは左の数。
4. N＝1000 なら、組は約50万通り。2秒で間に合う。

</details>

---

## 結果と、正しい読み方

| 何を測った | 数字 | 読み方 |
|---|---|---|
| 混ぜて分けたテストの正解率 | 97.7% | 2秒ちがいの、ほとんど同じ写真が、練習用とテスト用の両方に入っている（テストの93.8%）。本当の実力より高い |
| 録画を1本まるごとかくしたテストの正解率 | 86.4% | 知らない録画での実力に近い |
| 「鼻が肩より、画面の約1割前に出ていたら集中」と決めるだけの正解率（同じく、録画を1本まるごとかくしたテスト） | 92.5% | 100本の木より高い。仮説が、それだけ強い手がかりだった。ただし、差の多くは1本の長い録画（714件）から来ているので、録画を増やすと変わるかもしれない。21回目の挑戦で、自分で試せる |
| いつも「集中」と答えたときの正解率 | 67.8% | 何も考えない答え。くらべる相手 |
| いちばんよく使った数字 | head_forward 38.5% | 「よく使った」だけで、前か後ろかは分からない |
| 鼻が肩よりどれだけ前か（平均） | 集中 0.236、休憩 −0.016 | 集中のときほど前に出ていた。仮説に合う |
| 時間帯ごとの平均点 | 8時台 82.5%、15時台 31.6%、17時台 74.3% | 測ったのは2日だけ。何時がいちばんかは、まだ決められない |
| 集中が続いた長さの平均 | 生の点数 0.7分、20秒の平均 2.2分 | 人ではなく、はかり方が変わっただけ |

正解率は、レポートと同じ最初の2,640件（集中1,790、休憩850）で計算した。今のファイルには2,647件入っていて、全部使うと、上から97.2%、86.2%、92.4%、67.9%になる。だから、train.py を動かすと97.2%と出る。

### この研究の限界

- **ラベルは、自分で押したボタン。** AIが学んだのは「集中している状態」ではなく、「自分が集中していると判断したときの姿勢」
- **集中のデータは、ほぼ1日分。** 別の日や、別の人にも当たるかは、まだ分からない
- **カメラは、いつも同じ側に置く。** データの左右を反対にすると、集中の1,790件が、1件も集中と判定されなかった

## 苦労した点と、その解決

### Python 3.14 で mediapipe が入らない

エラーは `Could not find a version that satisfies the requirement mediapipe`。mediapipe は、中にC++で書かれた部分があり、Pythonの版ごとに作る必要がある。3.14は新しすぎて、まだ対応していなかった。Homebrewで Python 3.11 を入れて、venv を作り直して解決した。

**学んだこと：** 最新版が、いつも正しいわけではない。使いたい道具が対応している版を選ぶ。

同じことが mediapipe 自身にもある。いちばん新しい版（1.5.0）では、app.py の12行目の `mp.solutions` がなくなっていて動かない。だから、動く版を requirements.txt に書いてある。

### Chrome がカメラを許可しない

`http://` のページでは、Chromeが安全のためにカメラを止める。`chrome://flags` の「Insecure origins treated as secure」に、サーバーの住所を登録して解決した。

### 集中と休憩の数が、かたよっていた

はじめは、集中1,790件に対して休憩70件。このまま学ばせると「いつも集中と答えれば96%正解」という、なまけたAIになる。休憩を850件まで集め、`class_weight="balanced"` も使った。あとで調べると、850件まで集めたあとは、balanced を外しても正解率はほぼ同じだった。効いたのは、データを集めたことのほうだったと考えられる。

### 姿勢だけでは、見分けられないことがある

「首が疲れて後ろにたおれる」と「集中が切れて後ろにたおれる」は、同じ姿勢。直近10回の平均と、「30秒続いたら」という条件で、一瞬の動きを無視するようにした。

平均の取り方は、4つの方法の特徴をくらべて、いちばん説明しやすい単純移動平均を選んだ。

| 方法 | よいところ | 困るところ |
|---|---|---|
| 単純移動平均（採用） | いちばん説明しやすい。とびぬけた値にも、わりと強い | 反応の速さは、ふつう |
| 指数移動平均（EMA） | 反応がいちばん速い | 説明が、少しむずかしい |
| 中央値フィルタ | とびぬけた値に、いちばん強い | 値が、とびとびになる |
| 状態機械 | 動きの種類を見分けられる | 作るのが複雑 |

### 骨格の線を重ねる機能を作って、消した

カメラの映像に、33個の点をつないだ線を重ねた。見た目は派手だったが、2秒ごとの更新ではおくれて見え、集中度を知る役には立たなかった。見た目がよいだけの機能に、画面を使う価値はない。

## この研究に出てくる技術

自分の言葉で説明できるようになったら、印を付ける。

- [ ] venv（道具箱をプロジェクトごとに分ける）と、Pythonの版の使い分け
- [ ] Flaskで、住所（URL）ごとに関数を動かす。GETとPOSTのちがい
- [ ] JSONで、データをやり取りする
- [ ] Promiseと `.then`（終わったら、次にこれをして）
- [ ] Base64とJPEG。写真を文字にして送り、画像に戻す
- [ ] BGRとRGB。色の並びのちがい
- [ ] MediaPipeで、体の点を見つける
- [ ] 特徴量を自分で作る（うつむき度・前かがみ度）
- [ ] 練習用とテスト用に分ける理由と、分け方の落とし穴
- [ ] ランダムフォレスト（たくさんの木の平均）
- [ ] 正解率・適合率・再現率の読み方
- [ ] 移動平均と、連続を数えるしくみ
- [ ] IPアドレスとポート番号。0.0.0.0 と 127.0.0.1 のちがい
- [ ] gitの add・commit・push と、.gitignore

## 今後やりたいこと

- 目線の向きと、まばたきを調べる
- 状態機械で、「首をのばす」と「集中が切れる」を見分ける
- 何日も測って、何時にいちばん集中できるかを調べる
- micro:bit や Keyestudio のセンサーとつなぐ
- いつでも見られる、まとめの画面を作る

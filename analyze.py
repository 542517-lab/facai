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

total_minutes = len(entries) * INTERVAL_SECONDS / 60
focus_count = sum(1 for s in scores if s >= FOCUS_THRESHOLD)

print("■ 全体")
print("  測定回数:", len(entries), "回")
print("  測定時間:", round(total_minutes, 1), "分")
print("  平均集中度:", round(sum(scores) / len(scores), 1), "%")
print("  集中していた割合:", round(focus_count / len(scores) * 100, 1), "%")
print()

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

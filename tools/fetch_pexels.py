"""Download the real-footage test clips from Pexels:  python tools/fetch_pexels.py <out_dir>

Needs a Pexels API key in the PEXELS_API_KEY environment variable (free at
pexels.com/api). Saves each clip at about 720p as px_<id>.mp4. Then check each with
tools/real_check.py. The clips are free to use under the Pexels license; they are not
kept in the repository.
"""
import json, os, sys, urllib.request

CLIPS = {  # id: what makes it a test
    37396050: "handheld city walk, portrait, a camera held in the foreground",
    38834555: "slow walk down a paved path with hedges and a wall",
    4101528: "shaky 4-second street shot",
    31303944: "drone over houses, half the frame is cloudy sky",
    7347885: "interior push past furniture, tiled floor",
    5921059: "dash cam on a road with traffic",
    40273770: "park stroll, portrait phone",
    27684883: "walk up a park road, wide lens",
}


def get(url, key=None):
    req = urllib.request.Request(url, headers={"Authorization": key, "User-Agent": "autosolve-tests"} if key else
                                 {"User-Agent": "autosolve-tests"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "pexels"
    key = os.environ.get("PEXELS_API_KEY")
    if not key:
        sys.exit("Set PEXELS_API_KEY to your Pexels API key.")
    os.makedirs(out, exist_ok=True)
    for vid, what in CLIPS.items():
        path = os.path.join(out, f"px_{vid}.mp4")
        if os.path.exists(path):
            continue
        meta = json.loads(get(f"https://api.pexels.com/videos/videos/{vid}", key))
        files = [f for f in meta["video_files"] if f.get("height") and f["file_type"] == "video/mp4"
                 and min(f["height"], f["width"]) >= 700]
        best = min(files, key=lambda f: f["height"] * f["width"])
        with open(path, "wb") as fh:
            fh.write(get(best["link"]))
        print(f"{path}: {what} ({meta['user']['name']}, {meta['url']})")


if __name__ == "__main__":
    main()

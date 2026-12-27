"""Check the square Debug private-file handoff locally. Never run adb or install an app."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT/"android/app"
PKG = "org.oraclarva.mobile"
NAME = "square98-v1.zip"
destination = "files/"+NAME
ARCHIVE = ROOT/"data/local/conditioning98"/NAME


def script(digest):
    if not re.fullmatch("[0-9a-f]{64}",digest):
        raise ValueError("invalid square archive digest")
    # run-as starts at the application's private data directory. Publish only a
    # complete file, and never replace an existing installation or follow a link.
    return f"""set -eu
umask 077
test ! -L files
mkdir -p files
test ! -e {destination}
test ! -L {destination}
tmp=$(mktemp files/.square98.XXXXXX)
trap 'rm -f "$tmp"' EXIT
cat > "$tmp"
sum=$(sha256sum "$tmp")
test "${{sum%% *}}" = {digest}
ln "$tmp" {destination}
sha256sum {destination}"""


def check():
    attrs = "{http://schemas.android.com/apk/res/android}"
    manifest = ET.parse(APP/"src/debug/AndroidManifest.xml")
    activity, = [a for a in manifest.findall("application/activity")
                 if a.get(attrs+"name")==".SquareViewActivity"]
    if (activity.get(attrs+"enabled")!="${squareLauncher}" or activity.get(attrs+"exported")!="true"
            or activity.get(attrs+"taskAffinity")!=PKG+".square"
            or activity.find("intent-filter/action").get(attrs+"name")!="android.intent.action.MAIN"
            or activity.find("intent-filter/category").get(attrs+"name")!="android.intent.category.LAUNCHER"):
        raise ValueError("missing isolated square launcher")
    gradle = (APP/"build.gradle.kts").read_text()
    if f'applicationId = "{PKG}"' not in gradle or 'manifestPlaceholders["squareLauncher"] = squareDebug.get().toString()' not in gradle:
        raise ValueError("wrong application id or launcher gate")
    java = APP/"src/debug/java"/Path(*PKG.split("."))
    source = (java/"SquareBundle.java").read_text()
    digest = re.search(r'String ZIP = "([a-f0-9]{64})"',source)[1]
    for loader in ("SquareProbe","SquareLive"):
        if f'new File(root,"{NAME}")' not in (java/(loader+".java")).read_text():
            raise ValueError("bundle filename differs from loader")
    if ARCHIVE.is_symlink() or not ARCHIVE.is_file():
        raise ValueError("missing private square archive")
    with tempfile.TemporaryDirectory() as tmp, ARCHIVE.open("rb") as raw:
        subprocess.run(["sh","-c",script(digest)],stdin=raw,cwd=tmp,check=True,capture_output=True)
        copied = Path(tmp)/destination
        with copied.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                raise ValueError("staged bytes changed")
        if list(copied.parent.iterdir())!=[copied] or copied.stat().st_mode & 0o077:
            raise ValueError("unsafe private file layout")
        return dict(local_only=True,destination=destination,bytes=copied.stat().st_size,sha256=digest)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-command", metavar="SERIAL",help="Only print the future transfer command")
    args = parser.parse_args()
    report = check()
    print(json.dumps(report))
    if args.print_command:
        remote = shlex.join(["run-as",PKG,"sh","-c",script(report["sha256"])])
        print(shlex.join(["adb","-s",args.print_command,"shell","-T",remote]),"<",shlex.quote(str(ARCHIVE)))

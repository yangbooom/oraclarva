from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

import pytest
from tools.build_android_host_bridge import ROOT, jdk_home


def test_square_debug_loader(tmp_path):
    archive = ROOT/"data/local/conditioning98/square98-v1.zip"
    if not archive.is_file():
        pytest.skip("local square98-v1 archive unavailable")
    source = ROOT/"android/app/src"
    package = Path("org/oraclarva/mobile")
    loader = source/"debug/java"/package/"SquareBundle.java"
    assert not list((source/"main").rglob("SquareBundle.*"))
    assert loader.is_file()
    driver = tmp_path/"Check.java"
    driver.write_text("""
package org.oraclarva.mobile;
import java.io.*;
import java.nio.file.*;
class Check {
    public static void main(String[] args) throws Exception {
        File cache = new File(args[1]);
        try (SquareBundle s = SquareBundle.open(new File(args[0]),cache,args[2])) {
            if (!args[3].equals("ok")) throw new AssertionError("accepted bad request");
            for(File f : s.directory.toFile().listFiles())
                Files.copy(f.toPath(),cache.toPath().resolve(f.getName()));
        } catch (IOException | IllegalArgumentException error) {
            if(!error.getMessage().startsWith(args[3])) throw error;
        }
    }
}
""")
    jdk = jdk_home()/"bin"
    subprocess.run([jdk/"javac","--release","17","-d",tmp_path,loader,driver],check=True)
    def run(path, key, expected_status="invalid square trial"):
        ok = expected_status == "ok"
        cache = tmp_path/"cache"
        cache.mkdir()
        subprocess.run([jdk/"java","-Xmx32m","-cp",tmp_path,"org.oraclarva.mobile.Check",
                        path,cache,key,expected_status],check=True)
        if ok:
            with ZipFile(path) as z:
                seed = key.split("-")[1]
                expected = {Path(n).name:z.read(n) for n in z.namelist() if n.startswith(f"seed{seed}/")}
                expected["brain.olb"] = z.read("graphs/"+key+".olb")
            assert len(expected) == 12
            assert {f.name:f.read_bytes() for f in cache.iterdir()} == expected
            for f in cache.iterdir():
                f.unlink()
        cache.rmdir()

    run(archive,"0-0-0-0","ok")
    run(archive,"1-5-1-3","ok")
    for key in ("0-6-0-0","../bad","0-0-0-4"):
        run(archive,key)
    bad = tmp_path/"bad.zip"
    shutil.copyfile(archive,bad)
    with bad.open("r+b") as stream:
        stream.seek(50000)
        changed = stream.read(1)[0]^1
        stream.seek(50000)
        stream.write(bytes([changed]))
    run(bad.resolve(),"1-5-1-3","unknown square archive")
    bad.write_bytes(b"short")
    run(bad.resolve(),"0-0-0-0","invalid square archive")
    link = tmp_path/"link.zip"
    link.symlink_to(archive)
    run(link,"0-0-0-0","invalid square archive")

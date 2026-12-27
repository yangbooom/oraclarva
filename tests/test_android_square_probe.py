"""Offline protocol and digest tests only. Never open the research loop."""
import hashlib
from pathlib import Path
import subprocess

from tools.build_android_host_bridge import ROOT, jdk_home

APP = ROOT/"android/app/src"
PKG = Path("org/oraclarva/mobile")


def test_square_schedule_and_debug_only(tmp_path):
    cpp = APP/"main/cpp"
    driver = tmp_path/"edge.cpp"
    driver.write_text("""
#include "square_schedule.hpp"
#include <cassert>
using namespace square98;
int main() {
    static_assert(duration==11000 && onset==1000 && offset==3000);
    static_assert(!active(999) && active(1000) && active(2999) && !active(3000));
    assert((channels(0)==Targets{105,228,288,206,294,199}));
    assert((channels(1)==Targets{786,298,330,200,2,301}));
    assert(channels(2).empty());
    for(int i : {-1,3}) {
        try {channels(i); return 1;} catch (const std::invalid_argument&) {}
    }
}
""")
    exe = tmp_path/"edge"
    subprocess.run(["c++","-std=c++17","-I",cpp,driver,"-o",exe],check=True)
    subprocess.run([exe],check=True)
    for mode, indexed in (("Release","OFF"),("Debug","OFF")):
        result = subprocess.run(["cmake","-S",cpp,"-B",tmp_path/mode,"-DCMAKE_BUILD_TYPE="+mode,
                                 "-DORACLARVA_SQUARE_DEBUG=ON","-DORACLARVA_INDEXED_DEBUG="+indexed],
                                capture_output=True,text=True)
        assert result.returncode and "Square retrieval requires" in result.stderr


def test_square_digest_boundary(tmp_path):
    src = APP/"debug/java"/PKG
    driver = tmp_path/"DigestProbe.java"
    driver.write_text("""
package org.oraclarva.mobile;
class DigestProbe {
    public static void main(String[] args) throws Exception {
        SquareProbe p = new SquareProbe();
        byte[] row = new byte[(46+3066)*8];
        try { p.append(1,row); throw new AssertionError(); } catch(IllegalStateException expected) {}
        try { p.finish(new byte[3066*8]); throw new AssertionError(); } catch(IllegalStateException expected) {}
        row[0]=1;
        row[46*8]=2;
        for(int i=0;i<11000;i++) p.append(i,row);
        System.out.println(String.join(" ",p.finish(new byte[3066*8])));
        try { p.append(11000,row); throw new AssertionError(); } catch(IllegalStateException expected) {}
    }
}
""")
    jdk = jdk_home()/"bin"
    subprocess.run([jdk/"javac","--release","17","-d",tmp_path,src/"SquareBundle.java",
                    src/"SquareProbe.java",driver],check=True)
    result = subprocess.check_output([jdk/"java","-cp",tmp_path,"org.oraclarva.mobile.DigestProbe"],text=True)
    row = bytes([1])+bytes(46*8-1)
    prefix = row+bytes([2])+bytes(3066*8-1)
    assert result.split()==[hashlib.sha256(x).hexdigest() for x in (prefix*1000,row*11000,bytes(3066*8))]


def test_square_capture_identity_and_hashes():
    import json
    import sys
    import pytest
    sys.path.insert(0,str(ROOT/"tools"))
    from check_android_square_capture import validate
    row = dict(square="0-0-0-0", odor="blank", ticks=11000,
               prefix_sha256="a"*64, trace_sha256="b"*64, counts_sha256="c"*64)
    def capture(**changes):
        return "INSTRUMENTATION_RESULT: research="+json.dumps({**row,**changes})+"\nINSTRUMENTATION_CODE: -1"
    assert validate(capture(),row)==row
    for key,value in (("square","0-0-0-1"), ("odor","B"), ("ticks",11000.0), ("counts_sha256","d"*64),
                      ("trace_sha256","d"*64), ("prefix_sha256","d"*64)):
        with pytest.raises(ValueError):
            validate(capture(**{key:value}),row)


def test_host_capture_driver_without_jni(tmp_path):
    import sys
    sys.path.insert(0,str(ROOT/"tools"))
    from check_android_square_host import compile_driver
    from check_android_square_capture import validate

    # Substitute a Java-only source at compile time. No native library is loaded.
    (tmp_path/"SquareProbe.java").write_text("""
package org.oraclarva.mobile;
class SquareProbe {
    static String[] measure(java.io.File root, String key, String odor) {
        if (!root.isDirectory() || !key.equals("1-5-1-3") || !odor.equals("blank"))
            throw new AssertionError();
        return new String[]{"a".repeat(64),"b".repeat(64),"c".repeat(64)};
    }
}
""")
    (tmp_path/"SquareBundle.java").write_text("package org.oraclarva.mobile; class SquareBundle {}")
    cmd = compile_driver(tmp_path, tmp_path, tmp_path)
    raw = subprocess.check_output([*cmd,tmp_path,"1-5-1-3","blank"],text=True)
    row = dict(square="1-5-1-3",odor="blank",ticks=11000,prefix_sha256="a"*64,
               trace_sha256="b"*64,counts_sha256="c"*64)
    assert validate(raw,row)==row and "host JVM" in raw

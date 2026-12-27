"""Exercise the inner run-as payload in a private local working directory."""
import hashlib
import subprocess

from tools.check_android_square_delivery import destination, script


def test_square_delivery_atomic_and_private(tmp_path):
    raw = b"zip-like input\x00\xff"
    command = script(hashlib.sha256(raw).hexdigest())
    def receive(data):
        return subprocess.run(["sh","-c",command],cwd=tmp_path,input=data,capture_output=True)
    target = tmp_path/destination
    assert receive(raw[:-1]).returncode and not target.exists()
    assert not receive(raw).returncode and target.read_bytes()==raw
    assert target.stat().st_mode & 0o077 == 0
    assert receive(raw).returncode and target.read_bytes()==raw
    assert list(target.parent.iterdir())==[target]


def test_square_delivery_refuses_symlinks(tmp_path):
    other = tmp_path/"other"
    other.mkdir()
    (tmp_path/"files").symlink_to(other)
    run = subprocess.run(["sh","-c",script(hashlib.sha256(b"ok").hexdigest())],
                         cwd=tmp_path,input=b"ok",capture_output=True)
    assert run.returncode and not list(other.iterdir())

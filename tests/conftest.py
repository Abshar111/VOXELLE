import os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
# Tests must never write test profiles (e.g. "Riya", "Lakshmi") or readings into the real app data:
# everything goes to a throw-away folder instead of the AuraLoop folder.
os.environ.setdefault("AURALOOP_DATA", tempfile.mkdtemp(prefix="auraloop_test_"))

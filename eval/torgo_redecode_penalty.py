"""Re-run eval.torgo_audit decode (all rows, --force) with INFO logging so collapsed-loop events are counted."""
import logging, sys
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(name)s %(message)s")
from eval import torgo_audit
sys.argv = ["torgo_audit", "--force"]
torgo_audit.main()

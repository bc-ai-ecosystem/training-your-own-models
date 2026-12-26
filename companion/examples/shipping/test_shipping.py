import json
import tempfile
import unittest
from http.client import HTTPConnection
from http.server import HTTPServer
from pathlib import Path
from threading import Thread

from package import main
from serve import Handler, load


class Shipping(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "digits"
            main(out)
            path = out / "float/contract.json"
            card = json.loads(path.read_text())
            with HTTPServer(("127.0.0.1", 0), Handler) as server:
                server.predict = load(path.parent)
                for row, status in [(card["sample"], 200), ([17]*64, 400)]:
                    worker = Thread(target=server.handle_request)
                    worker.start()
                    client = HTTPConnection(*server.server_address, timeout=5)
                    client.request("POST", "/predict", json.dumps(row))
                    response = client.getresponse()
                    self.assertEqual(response.status, status)
                    if status == 200:
                        self.assertEqual(json.load(response)["digit"], card["label"])
                    client.close()
                    worker.join()
            path.write_text(json.dumps(dict(card, divisor=255)))
            with self.assertRaisesRegex(ValueError, "self-test"):
                load(path.parent)
            path.write_text(json.dumps(dict(card, labels=card["labels"][::-1])))
            with self.assertRaisesRegex(ValueError, "unknown contract"):
                load(path.parent)

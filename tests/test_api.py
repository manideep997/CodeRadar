import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from coderadar.api import create_app

class APITests(unittest.TestCase):
    def test_empty_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            with TestClient(create_app(Path(tmp),Path(tmp))) as client:
                self.assertEqual(client.get("/api/health").json(),{"ready":False,"documents":0})
                self.assertEqual(client.get("/api/search",params={"q":"parse url"}).status_code,503)
                self.assertEqual(client.get("/api/search",params={"q":"parse url","mode":"invalid"}).status_code,422)
                self.assertEqual(client.get("/").status_code,200)
                self.assertEqual(client.get("/static/app.js").status_code,200)
    def test_local_experiment(self):
        if not Path("artifacts/model.npz").exists() or not Path("data/pairs.jsonl").exists():
            self.skipTest("Run prepare and train first for real-corpus integration")
        with TestClient(create_app()) as client:
            self.assertTrue(client.get("/api/health").json()["ready"])
            for mode in ("lexical","neural","hybrid"):
                result=client.get("/api/search",params={"q":"parse URL","mode":mode,"k":3})
                self.assertEqual(result.status_code,200)
                self.assertEqual(len(result.json()["results"]),3)
            self.assertEqual(client.get("/api/metrics").status_code,200)

if __name__=="__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path
import numpy as np
from coderadar.data import extract_file, split_for
from coderadar.neural import DualEncoder
from coderadar.retrieval import tokenize, hashed, rank_metrics, row_standardize
from coderadar.search import SearchIndex

class DatasetTests(unittest.TestCase):
    def test_docstring_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"sample.py"
            path.write_text('def sum_values(values):\n    """Return the sum of every element."""\n    result = 0\n    for value in values:\n        result += value\n    return result\n')
            rows=list(extract_file(path,root))
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["query"],"Return the sum of every element.")
            self.assertNotIn(rows[0]["query"],rows[0]["code"])
            self.assertEqual(rows[0]["line"],1)
    def test_group_split(self):
        self.assertEqual(split_for("pkg/a",42),split_for("pkg/sub/b",42))

class RetrievalTests(unittest.TestCase):
    def test_tokenization(self):
        self.assertEqual(tokenize("parseURL parse_url 2"),["parse","url","parse","url","2"])
    def test_metrics(self):
        m=rank_metrics(np.array([[1,0],[2,1]],dtype=float),[0,1])
        self.assertAlmostEqual(m["mrr"],.75)
        self.assertEqual(m["recall@1"],.5)
    def test_standardize_constant(self):
        np.testing.assert_allclose(row_standardize(np.ones((1,3))),0)

class NeuralTests(unittest.TestCase):
    def test_gradient(self):
        model=DualEncoder(32,8,4)
        x=hashed(["read file","parse url"],32)
        e,cache=model.forward(x,"q")
        de=np.arange(e.size,dtype=np.float32).reshape(e.shape)/10
        grad=model.backward(e,cache,de,"q")["q2"]
        key=(2,1); orig=model.params["q2"][key].copy()
        eps=1e-3
        model.params["q2"][key]=orig+eps
        plus=float(np.sum(model.forward(x,"q")[0]*de))
        model.params["q2"][key]=orig-eps
        minus=float(np.sum(model.forward(x,"q")[0]*de))
        self.assertAlmostEqual(float(grad[key]),(plus-minus)/(2*eps),places=2)
    def test_training_save_load(self):
        model=DualEncoder(64,12,8)
        x=hashed(["read file","parse url","append value","convert date"],64)
        initial=model.train_batch(x,x)
        for _ in range(20):
            loss=model.train_batch(x,x)
        self.assertLess(loss,initial)
        emb=model.encode(x,"q")
        np.testing.assert_allclose(np.linalg.norm(emb,axis=1),1,rtol=1e-5)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"model.npz"
            model.save(path)
            np.testing.assert_allclose(DualEncoder.load(path).encode(x,"q"),emb)
    def test_search(self):
        rows=[{"id":"1","query":"read file content","code":"def read_file(): return open('file').read()","split":"train"},
              {"id":"2","query":"parse url address","code":"def parse_url(): return url.split('/')","split":"train"}]
        ix=SearchIndex(rows,DualEncoder(64,8,4),.5)
        self.assertEqual(ix.search("parse url",1,"lexical")[0]["id"],"2")

if __name__=="__main__":
    unittest.main()

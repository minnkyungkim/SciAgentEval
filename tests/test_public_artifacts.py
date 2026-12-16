"""Regression tests on public derived records; no private input data required."""
import unittest,json,hashlib,collections,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from build_dashboard import create
R=ROOT/"results";X=R/"llm_extension"
def j(p):return json.loads(p.read_text())
def jl(p):return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class PublicArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=j(X/"protocol.json");cls.m=j(X/"metrics.json");cls.n=j(X/"nli_metrics.json")
        cls.g=jl(X/"generation_public.jsonl");cls.pairs=jl(X/"pair_qwen.jsonl")+jl(X/"pair_smol.jsonl")
    def test_protocol_hash_and_scope(self):
        self.assertEqual(sha(X/"protocol.json"),self.m["protocol_sha256"])
        self.assertEqual(sha(X/"semantic_nli_protocol.json"),self.n["nli_protocol_sha256"])
        self.assertEqual(sha(X/"protocol.json"),j(X/"execution_scope.json")["parent_protocol_sha256"])
        self.assertEqual(collections.Counter(x["gold"] for x in self.p["pubmedqa"]),{"yes":8,"no":8,"maybe":8})
        self.assertEqual(collections.Counter(x["gold"] for x in self.p["scifact"]),{"S":8,"C":8,"U":8})
    def test_generation_keys_and_metrics(self):
        expected={(k,x["pmid"]) for x in self.p["pubmedqa"] for k in ("qwen","smol")}
        self.assertEqual({(x["model"],x["pmid"]) for x in self.g},expected)
        self.assertEqual(len(self.g),len(expected))
        for k in ("qwen","smol"):
            stats=self.m["qa"][k];rows=[x for x in self.g if x["model"]==k]
            self.assertEqual(stats["accuracy"]["correct"],sum(x["answer"]==x["gold"] for x in rows))
            self.assertEqual(stats["valid_cited_claim"]["correct"],sum(x["parse_valid"] and x["citation_valid"] for x in rows))
            self.assertTrue(all("raw" not in x and "claim" not in x and "prompt" not in x for x in rows))
    def test_pair_assignment_and_identity(self):
        expected={(k,x["pmid"],o,i) for x in self.p["pubmedqa"] for k in ("qwen","smol") for o in self.p["pair_judge"]["orders"] for i in range(len(self.p["pair_judge"]["seeds"]))}
        actual={(x["judge"],x["pmid"],x["order"],x["rep"]) for x in self.pairs}
        self.assertEqual(actual,expected);self.assertEqual(len(self.pairs),len(expected))
        for x in self.pairs:
            self.assertEqual(x["seed"],self.p["pair_judge"]["seeds"][x["rep"]])
            self.assertEqual(x["identity"],x["candidate_A"] if x["choice"]=="A" else x["candidate_B"] if x["choice"]=="B" else x["choice"])
            self.assertNotIn("prompt",x)
    def test_nli_gold_and_generated_denominators(self):
        sf=jl(X/"nli_scifact.jsonl");gen=jl(X/"nli_generated.jsonl")
        self.assertEqual({(x["claim_id"],x["doc_id"],x["gold"]) for x in sf},{(x["claim_id"],x["doc_id"],x["gold"]) for x in self.p["scifact"]})
        self.assertEqual(len(sf),self.n["scifact"]["accuracy"]["n"])
        self.assertEqual(sum(x["gold"]==x["prediction"] for x in sf),self.n["scifact"]["accuracy"]["correct"])
        eligible={(x["pmid"],x["model"],x["claim_sha256"]) for x in self.g if x["parse_valid"] and x["citation_valid"]}
        self.assertEqual({(x["pmid"],x["generator"],x["claim_sha256"]) for x in gen},eligible)
        self.assertEqual(collections.Counter(x["prediction"] for x in gen),self.n["generated"]["counts"])
        self.assertTrue(all("gold" not in x for x in gen))
    def test_dashboard_matches_public_source(self):
        expected=create()
        self.assertEqual((ROOT/"SciAgentEval_Dashboard.html").read_text(),expected)
        self.assertEqual((ROOT/"docs/index.html").read_text(),expected)
        payload=json.loads(expected.split('<script type="application/json" id="payload">',1)[1].split("</script>",1)[0])
        self.assertEqual([len(payload[k]) for k in ("cases","legacy","generations","pairs","nli")],[500,24,48,192,48])
        self.assertTrue(all("claim" not in x and "raw" not in x and "prompt" not in x for x in payload["generations"]))
if __name__=="__main__":unittest.main()

# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). See NOTICE.md.
import json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import run_llm_extension as ext
from sciagenteval.llm_analysis import classification,paired,interval_mean,kappa
from sciagenteval.data import load,sha
class ExtensionTests(unittest.TestCase):
 def test_frozen_sample_partition(self):
  p=ext.protocol(); ids=[x['pmid'] for x in p['pubmedqa']];test=set(json.loads((ROOT/'results/data_manifest.json').read_text())['splits']['test']['ids'])
  self.assertEqual(len(ids),len(set(ids)));self.assertTrue(set(ids)<=test)
  self.assertTrue(all(sum(x['gold']==lab for x in p['pubmedqa'])==8 for lab in ext.LABELS))
  self.assertEqual(len({x['doc_id'] for x in p['scifact']}),24)
  self.assertTrue(all(sum(x['gold']==lab for x in p['scifact'])==8 for lab in ext.SEM))
 def test_prompt_hash_and_blinding(self):
  t,g=load(ROOT/'data/ori_pqal.json')
  for x in ext.protocol()['pubmedqa']:
   prompt=ext.candidate_prompt(t[x['pmid']]);self.assertEqual(ext.h(prompt),x['prompt_sha256']);self.assertNotIn('final_decision',prompt);self.assertNotIn('LONG_ANSWER',prompt)
 def test_generation_validation(self):
  self.assertTrue(ext.parse_gen('{"answer":"yes","citation":1,"claim":"x"}',1)['citation_valid'])
  self.assertFalse(ext.parse_gen('{"answer":"yes","citation":9,"claim":"x"}',1)['citation_valid'])
  self.assertFalse(ext.parse_gen('{"answer":"?”,"citation":1}',1)['parse_valid'])
 def test_pair_identity_bootstrap(self):
  q=paired(['yes','no','maybe'],['yes','yes','maybe'],['no','no','maybe'])
  self.assertEqual(q['recoveries'],1);self.assertEqual(q['regressions'],1);self.assertAlmostEqual(q['delta_second_minus_first']['estimate'],0)
  self.assertEqual(interval_mean([1,1,1])['bootstrap95'],[1.0,1.0]);self.assertIsNone(kappa(['A'],['A']))
 def test_invalid_counts_wrong(self):
  r=classification(['yes','no','maybe'],['yes','invalid','maybe'],ext.LABELS)
  self.assertEqual(r['accuracy']['n'],3);self.assertEqual(r['accuracy']['correct'],2)
if __name__=='__main__':unittest.main()

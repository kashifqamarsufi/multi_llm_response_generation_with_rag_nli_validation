"""Replay real NLI on development fixtures with independent evidence per clause."""
import argparse
import json
from research.evidence import Passage, check_response
from validation.nli_validation import NLIValidator

def main():
    p=argparse.ArgumentParser()
    p.add_argument("out")
    args=p.parse_args()
    nli=NLIValidator()
    if not nli.available:
        raise RuntimeError("NLI unavailable")
    evidence=[Passage("fixture:fr","Paris is the capital of France."),
              Passage("fixture:au","Canberra is the capital of Australia.")]
    cases=[("both","Paris is the capital of France; Canberra is the capital of Australia.",True),
           ("unsupported","Paris is the capital of France; Canberra is the capital of Japan.",False),
           ("single","Canberra is the capital of Australia.",True)]
    with open(args.out,"x",encoding="utf-8") as f:
        for name,claim,expected in cases:
            value=check_response(claim,evidence,nli.validate)
            f.write(json.dumps(dict(case=name,claim=claim,fixture_expected=expected,**value))+"\n")

if __name__=="__main__":
    main()

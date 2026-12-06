import json
from pathlib import Path

from research.choice_study import prepare
from research.stance_study import split


def test_partition_excludes_shared_documents_and_related_claims():
    def row(i,text,doc):
        return {"id":i,"claim":text,"cited_doc_ids":[doc],"evidence":{str(doc):[]}}
    seen = [row(0,"red green blue four",1)]
    rows = [row(1,"unrelated words",1),row(2,"red green blue four five",2),
            row(3,"greenhouse",3),row(4,"berries",4),row(5,"squirrels",5)]
    parts = split(rows,seen,(1,1,1))
    assert sorted(sum(parts.values(),[])) == [3,4,5]


def test_choice_set_separates_answer_key_and_balances_positions(tmp_path):
    out = tmp_path/"choices"
    prepare(out)
    def read(name):
        return list(map(json.loads,(out/name).read_text().splitlines()))
    questions = read("questions.jsonl")
    keys = {r["id"]:r["correct"] for r in read("answer-key.jsonl")}
    assert len(keys)==len(questions)==6
    assert sum(q["options"][0]==keys[q["id"]] for q in questions)==3
    assert all(set(q)=={"id","options","question"} for q in questions)

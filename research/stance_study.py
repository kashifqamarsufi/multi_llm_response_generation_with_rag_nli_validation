"""Document-disjoint SciFact stance and retrieval study. See the frozen protocol."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from research.benchmark import write_jsonl
from research.evidence import Passage, PassageIndex, tokens
from research.runtime import file_digest
from research.runner import read_jsonl


def read_archive(path):
    with tarfile.open(path) as archive:
        def read(name):
            return list(map(json.loads, archive.extractfile(f"data/{name}.jsonl")))
        return read("claims_train"), read("claims_dev"), read("corpus")


def split(train, seen, sizes=(40, 16, 25)):
    def docs(row):
        return set(map(str, row["cited_doc_ids"])) | set(row["evidence"])
    used = set().union(*(docs(r) for r in seen))
    terms = [tokens(r["claim"]) for r in seen]
    chosen = []
    for row in sorted(train, key=lambda r: sha256(f"credibility-v1:{r['id']}".encode()).digest()):
        ids, words = docs(row), tokens(row["claim"])
        if not row["evidence"] or ids & used:
            continue
        if any(len(words & prev) >= .70 * len(words | prev) for prev in terms):
            continue
        chosen.append(row["id"])
        terms.append(words)
        used.update(ids)
        if len(chosen) == sum(sizes):
            break
    if len(chosen) != sum(sizes):
        raise ValueError(f"Only {len(chosen)} eligible claim groups")
    a, b, _ = sizes
    return dict(fit=chosen[:a], calibration=chosen[a:a+b], test=chosen[a+b:])


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def extract(rows, corpus, infer):
    abstracts = {str(d["doc_id"]): d["abstract"] for d in corpus}
    ids = sorted(abstracts, key=int)
    docs = {str(d["doc_id"]): d["title"] + " " + " ".join(d["abstract"]) for d in corpus}
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(docs[i] for i in ids)
    vocab = [tokens(docs[i]) for i in ids]
    for row in rows:
        claim = row["claim"]
        terms = tokens(claim)
        scores = (matrix @ vectorizer.transform([claim]).T).toarray().ravel()
        methods = {"cosine": scores, "overlap": np.array([len(terms & v) for v in vocab])}
        retrieval = {k: [ids[i] for i in np.argsort(-v, kind="stable")[:5]] for k,v in methods.items()}
        doc = min(row["evidence"], key=int)
        sentences = abstracts[doc]
        ranked = PassageIndex([Passage(str(i), s) for i,s in enumerate(sentences)]).ranked(claim, 3)
        labels = {r["label"] for r in row["evidence"][doc]}
        if len(labels) != 1:
            raise ValueError("Ambiguous document stance")
        windows = {}
        for mode, radius in (("sentence",0),("window",1)):
            values = []
            for p in ranked:
                i = int(p.source)
                premise = " ".join(sentences[max(0,i-radius):i+radius+1])
                pred = infer(claim,premise)
                values.append([pred["entailment"],pred["contradiction"]])
            windows[mode] = values
        yield {"id":row["id"],"label":labels.pop(),"document":doc,"annotated_documents":list(row["evidence"]),
               "retrieved":retrieval,"ranked_sentences":[int(p.source) for p in ranked],"scores":windows}


def features(rows, mode):
    out=[]
    for r in rows:
        pairs=r["scores"][mode]
        arr=np.asarray(pairs or [[0,0]], dtype=float)
        out.append([*arr.max(axis=0), *arr.mean(axis=0), *arr[0]])
    return np.array(out)


def analyze(groups):
    y={k:np.array([r["label"]=="SUPPORT" for r in v],dtype=int) for k,v in groups.items()}
    out={str(r["id"]):{"label":r["label"]} for r in groups["test"]}
    probabilities={}
    predictions={"majority":np.full(len(out),int(y["fit"].mean()>=.5))}
    for mode in ("sentence","window"):
        x={k:features(v, mode) for k,v in groups.items()}
        support, contra=x["test"][:,:2].T
        predictions[mode+"_gate"]=np.where(contra>=.8,0,np.where(support>=.8,1,-1))
        predictions[mode+"_forced"]=(support>=contra).astype(int)
        clf=XGBClassifier(n_estimators=32,max_depth=2,learning_rate=.08,n_jobs=1,random_state=42)
        clf.fit(x["fit"], y["fit"])
        raw=clf.predict_proba(x["test"])[:,1]
        cal=clf.predict(x["calibration"],output_margin=True).reshape(-1,1)
        scaler=LogisticRegression(random_state=42).fit(cal,y["calibration"])
        calibrated=scaler.predict_proba(clf.predict(x["test"],output_margin=True).reshape(-1,1))[:,1]
        for suffix,p in (("raw",raw),("calibrated",calibrated)):
            name=mode+"_xgb_"+suffix
            probabilities[name]=p
            predictions[name]=(p>=.5).astype(int)
    gold=y["test"]
    bootstrap=np.random.default_rng(42).integers(0,len(gold),size=(10000,len(gold)))
    report={}
    for name,v in predictions.items():
        correct=(v==gold).astype(float)
        delta=correct-(predictions["majority"]==gold)
        report[name]={"correct":int(correct.sum()),"answered":int((v>=0).sum()),
                      "correct_by_stance":[int(correct[gold==c].sum()) for c in (0,1)],
                      "difference_vs_majority_95ci":np.quantile(delta[bootstrap].mean(axis=1),[.025,.975]).tolist()}
        if name in probabilities:
            p=probabilities[name]
            report[name]["brier"]=float(np.mean((p-gold)**2))
            report[name]["sensitivity_correct"]={str(t):int(((p>=t)==gold).sum()) for t in (.3,.4,.5,.6,.7)}
        for i,row in enumerate(out.values()):
            row[name]=int(v[i])
            if name in probabilities:
                row[name+"_p"]=float(probabilities[name][i])
    retrieval={name:{str(k):sum(bool(set(r["retrieved"][name][:k]) & set(r["annotated_documents"])) for r in groups["test"]) for k in (1,3,5)} for name in ("cosine","overlap")}
    return {"n":len(out),"support":int(gold.sum()),"stance":report,"known_source_hits":retrieval},out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["freeze","run","summarize"])
    parser.add_argument("archive",type=Path)
    parser.add_argument("previous",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    train,dev,corpus=read_archive(args.archive)
    old=json.loads(args.previous.read_text())
    used=set(old["calibration"]+old["holdout"])
    partitions=split(train,dev+[r for r in train if r["id"] in used])
    manifest={"archive":file_digest(args.archive),"previous":file_digest(args.previous),"partitions":partitions}
    args.out.mkdir(exist_ok=True,parents=True)
    lock=args.out/"partition.json"
    if args.action=="freeze":
        save(lock,manifest)
        return
    if json.loads(lock.read_text())!=manifest:
        raise ValueError("Input or split changed")
    if args.action=="run":
        from validation.nli_validation import NLIValidator
        nli=NLIValidator()
        if not nli.available:
            raise RuntimeError("NLI unavailable")
        lookup={r["id"]:r for r in train}
        for k,ids in partitions.items():
            write_jsonl(args.out/(k+".jsonl"),extract([lookup[i] for i in ids],corpus,nli.validate))
    groups={k:read_jsonl(args.out/(k+".jsonl")) for k in partitions}
    if any([r["id"] for r in groups[k]]!=v for k,v in partitions.items()):
        raise ValueError("Output rows differ from locked partition")
    report,outputs=analyze(groups)
    if args.action=="summarize":
        if json.loads((args.out/"report.json").read_text())!=report or json.loads((args.out/"predictions.json").read_text())!=outputs:
            raise ValueError("Metrics differ on replay")
    else:
        save(args.out/"report.json",report)
        save(args.out/"predictions.json",outputs)


if __name__=="__main__":
    main()

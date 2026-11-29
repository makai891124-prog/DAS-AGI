"""Pinned evaluation datasets (downloaded on demand, never shipped).

Every file is fetched from the Hugging Face Hub (``HF_ENDPOINT`` or
huggingface.co, then hf-mirror.com) at a fixed commit and checked against its
SHA-256 (the Git-LFS object id) before use.  Files live in
``$DASMIND_HOME/eval``.  Licenses stay with the dataset authors:
WikiText (CC BY-SA 3.0), ARC (CC BY-SA 4.0), HellaSwag (MIT), PIQA (AFL-3.0),
WinoGrande (CC-BY), GSM8K (MIT), C-Eval (CC BY-NC-SA 4.0, research use).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..models import RemoteFile, download, home

WIKITEXT = ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3")
ARC = ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453")
HELLASWAG = ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76")
PIQA = ("baber/piqa", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1")
WINOGRANDE = ("allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5")
GSM8K = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")
CEVAL = ("ceval/ceval-exam", "617524a00b307ff6f9933702f724131fe12ca7ce")


def _f(src: tuple[str, str], name: str, size: int, sha: str) -> RemoteFile:
    repo, rev = src
    return RemoteFile("datasets/" + repo, rev, name, repo.replace("/", "__") + "__" + name.replace("/", "__"),
                      size, sha)


FILES = {
    "wikitext2_test": _f(WIKITEXT, "wikitext-2-raw-v1/test-00000-of-00001.parquet", 732610,
                         "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"),
    "wikitext2_train": _f(WIKITEXT, "wikitext-2-raw-v1/train-00000-of-00001.parquet", 6357543,
                          "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"),
    "arc_easy": _f(ARC, "ARC-Easy/test-00000-of-00001.parquet", 346257,
                   "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177"),
    "arc_challenge": _f(ARC, "ARC-Challenge/test-00000-of-00001.parquet", 203808,
                        "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"),
    "hellaswag": _f(HELLASWAG, "data/validation-00000-of-00001.parquet", 6315951,
                    "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"),
    "piqa": _f(PIQA, "piqa_validation.parquet", 299694,
               "2b17ee1215b1ceb2ddabf4c90a05c5a8b833bef9d207960f57d111c43a2080f3"),
    "winogrande": _f(WINOGRANDE, "winogrande_xl/validation-00000-of-00001.parquet", 85928,
                     "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1"),
    "gsm8k_test": _f(GSM8K, "main/test-00000-of-00001.parquet", 419088,
                     "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"),
    "gsm8k_train": _f(GSM8K, "main/train-00000-of-00001.parquet", 2306545,
                      "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"),
}

# C-Eval: labelled "val" split of all 52 subjects (the test split has no answers).
CEVAL_VAL = [
    ("accountant", 20546, "f99296e281ce47302c8fe49d5d1b3dc870677a0d926a7bef8bcbbfcee16128bd"),
    ("advanced_mathematics", 7833, "e05ed87c1ea558e378838ec9c33ec6aba139a65546001d61d8822cfd3df7c819"),
    ("art_studies", 7531, "8d7f0e954f19a586d05c47ef6a3fe1c5851090e3db834e3c8f693b6483b0f5aa"),
    ("basic_medicine", 6107, "41395a18f51c704a7233046aca1961a999f784f05576de180bea58a5b2abbec0"),
    ("business_administration", 11765, "b897dc81b061d1468900b9b38f9d697e291bda5d7f5b33d5de2db12e59afc4bc"),
    ("chinese_language_and_literature", 6646, "50f20440e7a7893303db46c7eb0ec3612e3ea85d0cf841cfbdd5e9898f861c9c"),
    ("civil_servant", 22397, "7018958b189d8018836d990b139b5bc30d778ce572091f4f213ab0b7f9053e59"),
    ("clinical_medicine", 7549, "c8d691d83dc21f5e4de2356dcbef544dec7196c43af164e4d2b497c4eae15bb6"),
    ("college_chemistry", 7916, "7da3751d4784480a07b91bd9433440f109b04951884449a0fc4ab8b7a7f378d7"),
    ("college_economics", 15142, "de20bf0e060430f0f1c98e0e0040735abeb2fbaaacd3f2d54a7b137ebf244079"),
    ("college_physics", 9912, "0e81a35b2dfa7e344d3eb666cd1308990c838c181f708030fd77f9dd81ef8a83"),
    ("college_programming", 14050, "23705408d1e4733ce877217c64a5e6ba21b0a8f65347ff64f1f6c7654b446377"),
    ("computer_architecture", 7875, "c1c5fab4950b04a91e1f9e0f024eae1f414e33dc47a4c02ec52650d1d319ae06"),
    ("computer_network", 7096, "f7dd2a0760c9ef14e569d6bde56f283a701ad61934e900e0b72fd29e32fd0f02"),
    ("discrete_mathematics", 8112, "7e04bdff838a745ff7118e47070ddca409fea61fe130672577945656dd9e2903"),
    ("education_science", 8789, "6f3a48fc3b60c03e44b2f32b1fdb214967e5112de3ba3631c9e3df24d1e77fe6"),
    ("electrical_engineer", 11201, "cbcca6c3a508836b21ead049b8342a380a1480f768acc6e3139873d8bccb335c"),
    ("environmental_impact_assessment_engineer", 10549, "73aac8698483ded8535dce22ab102081b8fa51f58442035edf46bf515518eed4"),
    ("fire_engineer", 12633, "a9378038b664757a83bd14355773e9849edc1e4a8030246e3e8aeeaf62a3cc18"),
    ("high_school_biology", 10031, "2177aa275ad4a2f972ddfd6aa318323c15fb136608200daa237f17528a37ecdd"),
    ("high_school_chemistry", 9916, "60d20961edd3318e1cb09df44e10e0101b6ec6c97332299f030b11fc48bb1953"),
    ("high_school_chinese", 15628, "1b3cb0cbba7393c1a3f555dad8205899fb991bca7e4c3adb123423ae6d6069b1"),
    ("high_school_geography", 7921, "4bad8dbc69442c2e2c57cabfc0d87e9c9b68f1271d5826787af678a5eeeedd85"),
    ("high_school_history", 11031, "67691bf762376036c778b70963fae896cf72289efefa4d6d450e9366981a8aec"),
    ("high_school_mathematics", 9968, "d0d33970cb39b68d63cbdcd708099825d04118562c8d940f46805b527907d9a3"),
    ("high_school_physics", 10576, "993415a68afbc7fe93e51027da272712c805fb95c6499c27cf5217041c559b43"),
    ("high_school_politics", 12920, "ecac3d54c9fd1cae10e8b9d834da29753755013c52bdafdbe5e366631b21234e"),
    ("ideological_and_moral_cultivation", 7519, "464ee51a7c011b424d0f28e58c11691c7a6a1bd3746e3118568ef8f7991d8aad"),
    ("law", 12126, "bc940e6ca738861c9204507f613feef75447d909c70996b94c8f61624c4b0d6d"),
    ("legal_professional", 16518, "07ed092ba4e5c3154bb8e54cce4dd20fcf4760f3d970704d4f4b82723bdce9c7"),
    ("logic", 19556, "e6729770934549cd4d038a6c7ae9a1448728237a262e30db87225c775aaddd05"),
    ("mao_zedong_thought", 9260, "a1540f6c8692375ae3b27238da805e5e45631edd7a1751af36d52dd796d1b767"),
    ("marxism", 8030, "e1bedacb86e74700b60cd1016ba68574b543f27e503e6b131ac8e976a6519e06"),
    ("metrology_engineer", 9648, "fa22568373b0394011b9984098bb4c818e2d687855ebb11722b8655f88a254d2"),
    ("middle_school_biology", 9567, "2d50c9b8702a2b5f71d6290dee07626c78895a3878c41a386560a8da6ccf3a89"),
    ("middle_school_chemistry", 9195, "a34a2b9312b8bcaf76cbf6d0fca49088bf2d001b8701d26912acb020eaf3f859"),
    ("middle_school_geography", 7195, "655590d36e68787ee87ce4ddaa54f90ddb60f477acdbf6d6e18dd1f0e2eb0f63"),
    ("middle_school_history", 9991, "83ba0d7e3d1e05286de0794ec0202e83e74af2b777681c7c30664e96dc7e250b"),
    ("middle_school_mathematics", 9448, "ddd771e85a96c091f45e7ea6bb6522f74e03e93e91c48e9f3dac11b8c5db3790"),
    ("middle_school_physics", 9782, "bd9ee6cfb116711a57393c0d4cdf12fb2d0bda6c1faa13e7f364d401941e220c"),
    ("middle_school_politics", 11323, "db974bc6ed17192998d95f3bae187470606f42b0c7e0bf31a544fd0b69ede594"),
    ("modern_chinese_history", 8724, "e929497b84918ec9860925167ad1ed13362ccc6d0575b8267235647c829c374a"),
    ("operating_system", 7142, "e3b4d7b1d959c06cbca221535fb84ad697f9c8b88a1f91de6a2007b3bca78840"),
    ("physician", 11796, "edc55a74f63c3c417da5a394ec0b1441f365946f3f226ec8959449d19e2c93ec"),
    ("plant_protection", 7105, "7db8bdf498cf8049f5ba7c94b468ce2316ac647d1e0cd723d42b42d6bf973f04"),
    ("probability_and_statistics", 8668, "f1dccb78d4f9184e7fbf5fe5c7f98fa59b49db817e0cd7cf40019d95a2cf5911"),
    ("professional_tour_guide", 7924, "20d71b037cee629549ac1f2d6b5c8522b693c91381ad6c15c3795cfccbc9d247"),
    ("sports_science", 7031, "0c7ef158b24787ce1e10465571c485869f4fbc3f700f7758ca3a4f403f204a4a"),
    ("tax_accountant", 20057, "ddded210a4dd031794c47d27406b1079905ab1d6b11b7b3c116821dc0202b0f2"),
    ("teacher_qualification", 14463, "d230bdc88779b5d9ea97f2967d196f7cf89f8e8838aafb64e7c157fdcfe293ee"),
    ("urban_and_rural_planner", 14336, "085be7aa2a4e22cd68fec7979132cc1205d351a216d1cb4ecb6f0bc8883d29b6"),
    ("veterinary_medicine", 8022, "96c35c3e0dc9fc5ce4405323d56ebf3d6212eef608d224dc0a1ec53c4955555d"),
]
for _s, _n, _h in CEVAL_VAL:
    FILES["ceval_" + _s] = _f(CEVAL, f"{_s}/val-00000-of-00001.parquet", _n, _h)


def eval_dir() -> Path:
    return home() / "eval"


def fetch(key: str) -> Path:
    """Download (if needed, SHA-256 checked) and return the local path of one pinned file."""
    rf = FILES[key]
    p = eval_dir() / rf.local
    if p.exists() and p.stat().st_size == rf.size:
        return p
    return download(rf, dest=eval_dir())


def read(key: str):
    import pyarrow.parquet as pq

    return pq.read_table(fetch(key)).to_pylist()


@dataclass
class MCItem:
    """Multiple choice: score each ``context + choice`` continuation."""
    task: str
    context: str
    choices: list[str]
    label: int
    # PIQA/ARC/HellaSwag: the choice is a continuation of a shared context.
    # WinoGrande: the *context* varies (partial evaluation, see harness).
    contexts: list[str] | None = None


def _hs_preprocess(t: str) -> str:
    import re

    t = t.strip().replace(" [title]", ". ")
    t = re.sub("\\[.*?\\]", "", t)
    return t.replace("  ", " ")


def load_mc(task: str) -> list[MCItem]:
    """Items in the lm-evaluation-harness formulation of each task."""
    if task in ("arc_easy", "arc_challenge"):
        out = []
        for r in read(task):
            labels = list(r["choices"]["label"])
            if r["answerKey"] not in labels:
                continue
            out.append(MCItem(task, f"Question: {r['question']}\nAnswer:",
                              [" " + c for c in r["choices"]["text"]], labels.index(r["answerKey"])))
        return out
    if task == "hellaswag":
        out = []
        for r in read(task):
            ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
            out.append(MCItem(task, _hs_preprocess(r["activity_label"] + ": " + ctx),
                              [" " + _hs_preprocess(e) for e in r["endings"]], int(r["label"])))
        return out
    if task == "piqa":
        return [MCItem(task, f"Question: {r['goal']}\nAnswer:", [" " + r["sol1"], " " + r["sol2"]], int(r["label"]))
                for r in read(task)]
    if task == "winogrande":
        out = []
        for r in read(task):
            i = r["sentence"].index("_")
            cont = " " + r["sentence"][i + 1:].strip()
            ctxs = [r["sentence"][:i] + r["option1"], r["sentence"][:i] + r["option2"]]
            out.append(MCItem(task, "", [cont, cont], int(r["answer"]) - 1, contexts=ctxs))
        return out
    if task == "ceval":
        out = []
        for s, _, _ in CEVAL_VAL:
            for r in read("ceval_" + s):
                q = (f"以下是单项选择题，请选出其中的正确答案。\n\n{r['question']}\n"
                     f"A. {r['A']}\nB. {r['B']}\nC. {r['C']}\nD. {r['D']}\n答案：")
                out.append(MCItem("ceval:" + s, q, ["A", "B", "C", "D"], "ABCD".index(r["answer"])))
        return out
    raise KeyError(task)


def load_wikitext(split: str = "test") -> str:
    return "".join(r["text"] for r in read("wikitext2_" + split))


def load_gsm8k(split: str = "test") -> list[dict]:
    out = []
    for r in read("gsm8k_" + split):
        ans = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"question": r["question"], "answer": ans, "solution": r["answer"]})
    return out

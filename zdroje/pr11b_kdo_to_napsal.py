# -*- coding: utf-8 -*-
"""Prakticka prednaska 11b - Kdo to napsal? (soutez Kaggle Name That LLM).

Notebook k vyzkouseni pro studenty; na prednasce se jen ukaze (deck
UMIN_DL_11b_kdo_to_napsal.tex). Cisla v decku pochazeji z behu
prednasky/dl11b_experimenty.py, ktery pouziva tytez funkce a tytez seedy.
Data soutez zakazuje sirit dal -- kazdy si je stahne sam.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbbuild import md, code, task, build

CELLS = [

md("""
**Cíle**

- Na jedné úloze vystřídat modely z přednášek 7–10 a poctivě je porovnat.
- Vědět, proč se validační data dělí podle promptů, a ne náhodně.
- Podívat se modelu „pod ruce“: které tokeny prozradí autora (saliency)
  a proč váhy attention nejsou vysvětlení.
- Použít předtrénovaný encoder dvakrát: zmrazený a doladěný.
- Doladit jazykový model metodou LoRA, která učí jen malé matice.

Navazuje na **přednášky 7–11** (konvoluce, sekvence, Transformer, přenos učení,
LLM). Deck k přednášce je *11b. Kdo to napsal?*
"""),

md("""
## 1) Příprava

**Data.** Soutěž [Name That LLM](https://www.kaggle.com/competitions/name-that-llm)
dovoluje data používat ke studiu, ale ne je šířit dál. Proto nejsou v tomto
repozitáři a každý si je stáhne sám:

- **Kaggle notebook:** *Add Input → Competitions → Name That LLM*; data jsou pak
  v `/kaggle/input/competitions/name-that-llm`.
- **Colab nebo vlastní počítač:** přihlásit se do soutěže na Kaggle (*Join
  Competition*), vytvořit API token (*Settings → API*) a pak
  `kaggle competitions download -c name-that-llm` a rozbalit.

Cestu nastavte jednou, v proměnné `DATA` níže. Kroky 2–8 běží i na CPU
(desítky sekund až minuty), doladění v oddílu 9 potřebuje GPU
(Colab nebo Kaggle, T4).
"""),

code("""
import os, re, time, math
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

DATA = "/kaggle/input/competitions/name-that-llm"      # Kaggle
if not os.path.exists(DATA):
    DATA = os.environ.get("NTL_DATA", "./name-that-llm")   # Colab / vlastni pocitac

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
print("torch", torch.__version__, "| zarizeni:", DEV)
"""),

md("""
## 2) Data a dělení podle promptů

Každý z 18 modelů odpověděl na každý ze 150 promptů právě jednou. Skrytý test
na Kaggle má **jiné prompty**. Validaci proto oddělíme po celých promptech:
30 promptů (540 textů) stranou, 120 promptů na trénování.
"""),

code("""
df = pd.read_csv(os.path.join(DATA, "train.csv"))
FIRMA = {"claude": "Anthropic", "gemini": "Google", "gpt": "OpenAI",
         "glm": "ZAI", "kimi": "Moonshot", "qwen": "Qwen"}

def firma(m):
    return FIRMA[re.match(r"[a-z]+", m).group(0)]

TRIDY = sorted(df.model.unique(), key=lambda m: (firma(m), m))
y_all = df.model.map({m: i for i, m in enumerate(TRIDY)}).values
F_ALL = np.array([firma(m) for m in TRIDY])
print(df.shape, "|", df.prompt_id.nunique(), "promptu |", len(TRIDY), "trid")
print(df.text.str.split().str.len().describe()[["min", "50%", "max"]])
print()
print(df.model.iloc[0], ":", df.text.iloc[0][:300], "...")
"""),

code("""
def rozdel_podle_promptu(df, n_val=30, seed=0):
    prompty = np.array(sorted(df.prompt_id.unique()))
    rng = np.random.RandomState(seed)
    val_p = set(prompty[rng.permutation(len(prompty))[:n_val]])
    je_val = df.prompt_id.isin(val_p).values
    return np.where(~je_val)[0], np.where(je_val)[0]

tr, va = rozdel_podle_promptu(df)
Ttr, Tva = df.text.values[tr], df.text.values[va]
ytr, yva = y_all[tr], y_all[va]
print("trenovacich", len(tr), "| validacnich", len(va))

def bal_acc(y, p):
    # metrika souteze: prumer uspesnosti (recall) pres tridy
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean([(p[y == k] == k).mean() for k in np.unique(y)]))

def acc_firma(y, p):
    return float((F_ALL[np.asarray(y)] == F_ALL[np.asarray(p)]).mean())
"""),

md("""
Než začneme modelovat: na jakých znacích se modely liší? Podíl textů, které
obsahují dlouhou pomlčku (—).
"""),

code("""
podil = {m: df.text[df.model == m].str.contains("\\u2014", regex=False).mean() for m in TRIDY}
for m in TRIDY:
    print("%-24s %-10s %3.0f %%" % (m, firma(m), 100 * podil[m]))
"""),

md("""
## 3) Baseline: TF-IDF a logistická regrese

Znakové n-gramy (1–4) a slovní n-gramy (1–2), **bez převodu na malá písmena**:
velká písmena a interpunkce jsou u autorství důležité. Nad tím obyčejná
logistická regrese (přednáška 3).
"""),

code("""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack

def tfidf_model(Ttr, ytr, znaky=True, slova=True, lowercase=False, C=10.0):
    casti = []
    if znaky:
        casti.append(TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2,
                                     sublinear_tf=True, lowercase=lowercase,
                                     max_features=200000))
    if slova:
        casti.append(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                     sublinear_tf=True, lowercase=lowercase,
                                     token_pattern=r"\\w+|[^\\w\\s]"))
    X = hstack([v.fit_transform(Ttr) for v in casti]).tocsr()
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit(X, ytr)
    transform = lambda T: hstack([v.transform(T) for v in casti]).tocsr()
    return clf, transform, casti

t0 = time.time()
clf, trf, casti = tfidf_model(Ttr, ytr)
P_tfidf = clf.predict_proba(trf(Tva))
print("TF-IDF: balanced accuracy %.4f, spravna firma %.4f  (%.0f s)"
      % (bal_acc(yva, P_tfidf.argmax(1)), acc_firma(yva, P_tfidf.argmax(1)), time.time() - t0))
print("nahodny odhad: %.4f" % (1 / 18))
"""),

md("""
**Co se stane, když dělení poruší prompty.** Stejný model, ale validační texty
vybrané náhodně: texty k témuž promptu jsou pak v trénovacích i validačních datech.
*Tipněte si předem:* vyjde víc, nebo méně?
"""),

code("""
perm = np.random.RandomState(0).permutation(len(df))
va_r, tr_r = perm[:len(va)], perm[len(va):]
c2, t2, _ = tfidf_model(df.text.values[tr_r], y_all[tr_r])
print("nahodne deleni: %.4f" % bal_acc(y_all[va_r], c2.predict(t2(df.text.values[va_r]))))
"""),

md("""
Nejsilnější příznaky několika tříd (`z:` znakový n-gram, `s:` slovní):
"""),

code("""
jmena = np.concatenate([["z:" + s for s in casti[0].get_feature_names_out()],
                        ["s:" + s for s in casti[1].get_feature_names_out()]])
for m in ("claude-opus-5", "gemini-3.8-flash", "gpt-5.6-sol", "kimi-k3"):
    k = TRIDY.index(m)
    print("%-18s" % m, [jmena[j] for j in np.argsort(-clf.coef_[k])[:10]])
"""),

md("""
## 4) Konvoluce nad tokeny

Text rozdělíme na slova a interpunkci (velká písmena zůstávají), slovník
postavíme jen z trénovacích textů. Konvoluční filtr šířky 3 je detektor
trigramu, max-pooling přes čas říká „někde v textu se vyskytl“ (Kim, 2014).
"""),

code("""
TOKEN_RE = re.compile(r"\\w+|[^\\w\\s]")

def tokeny(s):
    return TOKEN_RE.findall(s)

def slovnik(texty, min_cetnost=2):
    c = Counter(t for s in texty for t in tokeny(s))
    vocab = ["<pad>", "<unk>"] + sorted(t for t, n in c.items() if n >= min_cetnost)
    return {t: i for i, t in enumerate(vocab)}

def zakoduj(texty, vocab, max_len=320):
    X = np.zeros((len(texty), max_len), dtype=np.int64)
    L = np.zeros(len(texty), dtype=np.int64)
    for i, s in enumerate(texty):
        ids = [vocab.get(t, 1) for t in tokeny(s)][:max_len]
        X[i, :len(ids)] = ids
        L[i] = len(ids)
    return torch.tensor(X), torch.tensor(L)

VOCAB = slovnik(Ttr)
IVOCAB = {i: t for t, i in VOCAB.items()}
Xtr, Ltr = zakoduj(Ttr, VOCAB)
Xva, Lva = zakoduj(Tva, VOCAB)
Ytr, Yva = torch.tensor(ytr), torch.tensor(yva)
print("slovnik:", len(VOCAB), "| tokenu na text (median):", int(Ltr.median()))
print(tokeny(Ttr[0])[:20])
"""),

code("""
class TextCNN(nn.Module):
    \"\"\"Kim (2014): embedding, konvoluce sirek 3,4,5, max-pooling pres cas.\"\"\"
    def __init__(self, n_vocab, n_trid=18, d=128, filtru=100, sirky=(3, 4, 5), p=0.5):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, d, padding_idx=0)
        self.konv = nn.ModuleList([nn.Conv1d(d, filtru, k) for k in sirky])
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(filtru * len(sirky), n_trid)

    def priznaky(self, e):                       # e: (B, T, d)
        e = e.transpose(1, 2)                    # (B, d, T) -- Conv1d chce kanaly 2.
        return torch.cat([F.relu(k(e)).max(dim=2).values for k in self.konv], 1)

    def forward(self, x, delky=None, e=None):
        if e is None:
            e = self.emb(x)
        return self.out(self.drop(self.priznaky(e)))

def predikuj(model, X, L, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(X[i:i + bs].to(DEV), L[i:i + bs].to(DEV)).float().cpu())
    return torch.cat(out)

def trenuj(model, X, L, Y, epoch=15, lr=1e-3, bs=32, seed=0, wd=1e-2, Xv=None, Lv=None,
           Yv=None, oriznout=None):
    \"\"\"AdamW, krizova entropie; vraci historii (epocha, train_loss, val_bal_acc).\"\"\"
    g = torch.Generator().manual_seed(seed)
    model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    hist = []
    for ep in range(1, epoch + 1):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        celk, n = 0.0, 0
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]
            xb, lb, yb = X[j].to(DEV), L[j].to(DEV), Y[j].to(DEV)
            if oriznout:
                lb = lb.clamp(max=oriznout)
                xb = xb[:, :oriznout]
            loss = F.cross_entropy(model(xb, lb), yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            celk += loss.item() * len(j); n += len(j)
        rec = [ep, celk / n]
        if Xv is not None:
            xv, lv = (Xv[:, :oriznout], Lv.clamp(max=oriznout)) if oriznout else (Xv, Lv)
            rec.append(bal_acc(Yv.numpy(), predikuj(model, xv, lv).argmax(1).numpy()))
        hist.append(rec)
    return hist

def nova(trida, seed):
    torch.manual_seed(seed)
    return trida(len(VOCAB)).to(DEV)
"""),

code("""
cnn = nova(TextCNN, 0)
print("parametru:", sum(p.numel() for p in cnn.parameters()))
t0 = time.time()
h = trenuj(cnn, Xtr, Ltr, Ytr, epoch=15, seed=0, Xv=Xva, Lv=Lva, Yv=Yva)
for ep, loss, acc in h[::2]:
    print("epocha %2d  train loss %.3f  val %.4f" % (ep, loss, acc))
print("%.0f s" % (time.time() - t0))
"""),

md("""
**Co se naučily filtry.** Pro filtry šířky 3 s největší výstupní vahou
najdeme trigramy, na které nejsilněji reagují.
"""),

code("""
cnn.eval()
with torch.no_grad():
    A = torch.cat([F.relu(cnn.konv[0](cnn.emb(Xtr[i:i + 256].to(DEV)).transpose(1, 2))).cpu()
                   for i in range(0, len(Xtr), 256)])          # (N, 100, T-2)
T = A.shape[2]
A = A * (torch.arange(T)[None] < (Ltr - 2).clamp(min=1)[:, None])[:, None, :]
Wout = cnn.out.weight.detach().cpu()[:, :100]
for f in Wout.max(0).values.argsort(descending=True)[:6].tolist():
    top = A[:, f, :].flatten().topk(400).indices.tolist()
    ngr = Counter(" ".join(IVOCAB[int(k)] for k in Xtr[n, t:t + 3].tolist())
                  for n, t in (divmod(ix, T) for ix in top))
    trida = TRIDY[int(Wout[:, f].argmax())]
    print("filtr %2d -> %-18s %s" % (f, trida, [g for g, _ in ngr.most_common(4)]))
"""),

md("""
## 5) Saliency: které tokeny model prozradily

Gradient logitu správné třídy podle embeddingu, skalárně vynásobený
embeddingem (*gradient × vstup*). Kladná hodnota znamená, že token
rozhodnutí pro tuto třídu podpořil (Simonyan et al., 2014).
"""),

code("""
def saliency(model, x, delka, trida):
    model.eval()
    e = model.emb(x[None].to(DEV)).detach().requires_grad_(True)
    with torch.backends.cudnn.flags(enabled=False):     # GRU: gradient i v rezimu eval
        z = model(x[None].to(DEV), torch.tensor([delka], device=DEV), e=e)
        z[0, trida].backward()
    s = (e.grad[0] * e[0]).sum(1)[:delka]
    return s.detach().cpu().numpy()

from IPython.display import HTML, display

def obarvi(toks, w, rgb="220,40,40"):
    w = np.clip(np.asarray(w, float), 0, None); w = w / (w.max() + 1e-12)
    return " ".join('<span style="background:rgba(%s,%.2f)">%s</span>'
                    % (rgb, a, t.replace("<", "&lt;")) for t, a in zip(toks, w))

pred = predikuj(cnn, Xva, Lva).argmax(1).numpy()
for rod in ("claude", "gpt", "gemini"):
    i = [i for i in np.where(pred == yva)[0]
         if TRIDY[yva[i]].startswith(rod) and 40 <= Lva[i] <= 60][0]
    s = saliency(cnn, Xva[i], int(Lva[i]), int(yva[i]))
    toks = [IVOCAB[int(t)] for t in Xva[i, :Lva[i]].tolist()]
    display(HTML("<b>%s</b>: %s" % (TRIDY[yva[i]], obarvi(toks, s))))
"""),

md("""
## 6) Obousměrná GRU

Rekurentní síť čte text token po tokenu (přednáška 8). `pack_padded_sequence`
zajistí, že poslední skrytý stav je opravdu za posledním tokenem, a ne za
výplní.
"""),

code("""
class GRUKlas(nn.Module):
    \"\"\"obousmerna GRU; vystup = posledni skryte stavy obou smeru\"\"\"
    def __init__(self, n_vocab, n_trid=18, d=128, h=128, p=0.5):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, d, padding_idx=0)
        self.gru = nn.GRU(d, h, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(2 * h, n_trid)

    def forward(self, x, delky, e=None):
        if e is None:
            e = self.emb(x)
        pk = nn.utils.rnn.pack_padded_sequence(e, delky.clamp(min=1).cpu(),
                                               batch_first=True, enforce_sorted=False)
        _, hN = self.gru(pk)                     # hN: (2, B, h)
        return self.out(self.drop(torch.cat([hN[0], hN[1]], 1)))

gru = nova(GRUKlas, 0)
t0 = time.time()
h = trenuj(gru, Xtr, Ltr, Ytr, epoch=15, seed=0, Xv=Xva, Lv=Lva, Yv=Yva)
print("GRU: val %.4f  (%.1f s na epochu)" % (h[-1][2], (time.time() - t0) / 15))
"""),

md("""
## 7) GRU s attention pooling

Místo posledního stavu vážený průměr všech skrytých stavů. Váhy attention
počítá malá síť ze stavů samotných a softmax je normuje na součet 1
(přednášky 8 a 9).
"""),

code("""
class GRUAttn(nn.Module):
    \"\"\"GRU + attention pooling: vazeny prumer vsech skrytych stavu\"\"\"
    def __init__(self, n_vocab, n_trid=18, d=128, h=128, p=0.5):
        super().__init__()
        self.emb = nn.Embedding(n_vocab, d, padding_idx=0)
        self.gru = nn.GRU(d, h, batch_first=True, bidirectional=True)
        self.W = nn.Linear(2 * h, 2 * h)
        self.v = nn.Linear(2 * h, 1, bias=False)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(2 * h, n_trid)
        self.vahy = None

    def forward(self, x, delky, e=None):
        if e is None:
            e = self.emb(x)
        pk = nn.utils.rnn.pack_padded_sequence(e, delky.clamp(min=1).cpu(),
                                               batch_first=True, enforce_sorted=False)
        H, _ = self.gru(pk)
        H, _ = nn.utils.rnn.pad_packed_sequence(H, batch_first=True, total_length=x.shape[1])
        skore = self.v(torch.tanh(self.W(H))).squeeze(2)          # (B, T)
        maska = torch.arange(x.shape[1], device=x.device)[None] < delky[:, None]
        skore = skore.masked_fill(~maska, float("-inf"))
        a = torch.softmax(skore, 1)                               # vahy attention
        self.vahy = a.detach()
        return self.out(self.drop((a.unsqueeze(2) * H).sum(1)))

ga = nova(GRUAttn, 0)
h = trenuj(ga, Xtr, Ltr, Ytr, epoch=15, seed=0, Xv=Xva, Lv=Lva, Yv=Yva)
print("GRU + attention: val %.4f" % h[-1][2])
"""),

md("""
Váhy attention (modře) a saliency (červeně) na stejném textu. Kdyby váhy
attention vysvětlovaly rozhodnutí, obě obarvení by se shodovala
(Jain a Wallace, 2019).
"""),

code("""
from scipy.stats import spearmanr
pred = predikuj(ga, Xva, Lva).argmax(1).numpy()
i = [i for i in np.where(pred == yva)[0] if 40 <= Lva[i] <= 60][0]
n = int(Lva[i])
predikuj(ga, Xva[i:i + 1], Lva[i:i + 1])
a = ga.vahy[0, :n].cpu().numpy()
s = np.abs(saliency(ga, Xva[i], n, int(yva[i])))
toks = [IVOCAB[int(t)] for t in Xva[i, :n].tolist()]
display(HTML("<b>attention</b>: " + obarvi(toks, a, "40,80,220")))
display(HTML("<b>saliency</b>: " + obarvi(toks, s)))
print("%s, Spearmanova korelace %.2f" % (TRIDY[yva[i]], spearmanr(a, s).statistic))
"""),

md("""
## 8) Předtrénovaný encoder, zmrazený

BERT z přednášky 9 použijeme jako hotový extraktor příznaků: průměr
výstupů přes tokeny (bez výplně) a nad tím logistická regrese. Nic se
nedolaďuje, takže to běží i na CPU (pár minut), na GPU desítky sekund.
Porovnáme verzi, která rozlišuje velká písmena (*cased*), s verzí, která
všechno převede na malá (*uncased*).
"""),

code("""
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import StandardScaler

for jmeno in ("google-bert/bert-base-cased", "google-bert/bert-base-uncased"):
    print(jmeno.split("/")[1], AutoTokenizer.from_pretrained(jmeno).tokenize(Tva[0][:90]))
"""),

code("""
def vektory(jmeno, texty, max_len=512, bs=32):
    tok = AutoTokenizer.from_pretrained(jmeno)
    model = AutoModel.from_pretrained(jmeno, dtype=torch.float32).to(DEV).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texty), bs):
            b = tok(list(texty[i:i + bs]), padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt").to(DEV)
            H = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(2).float()      # vypln se neprumeruje
            out.append(((H * m).sum(1) / m.sum(1)).float().cpu())
    return torch.cat(out).numpy()

def sonda(Vtr, ytr, Vva, C=1.0):
    sc = StandardScaler().fit(Vtr)
    clf = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Vtr), ytr)
    return clf.predict_proba(sc.transform(Vva))

for jmeno in ("google-bert/bert-base-cased", "google-bert/bert-base-uncased"):
    t0 = time.time()
    V = vektory(jmeno, df.text.values)
    P = sonda(V[tr], ytr, V[va], C=0.01)
    print("%-16s zmrazeny + log. regrese: %.4f  (%.0f s)"
          % (jmeno.split("/")[1], bal_acc(yva, P.argmax(1)), time.time() - t0))
"""),

md("""
## 9) Doladění celé sítě (na doma, GPU)

Celý BERT i s novou výstupní vrstvou učíme malým krokem ($2\\cdot10^{-5}$)
s warm-upem (přednáška 10). Na T4 v Colabu trvá šest epoch zhruba
deset minut, proto se na přednášce jen ukáže výsledek. Funkci použijete
v úkolu 2.
"""),

code("""
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

def predikuj_hf(model, tok, texty, max_len=512, bs=64, maska=True, strana="right",
                rezim_eval=True):
    model.train(not rezim_eval)
    tok.padding_side = strana
    out = []
    with torch.no_grad():
        for i in range(0, len(texty), bs):
            x = tok(list(texty[i:i + bs]), padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt").to(DEV)
            if not maska:
                x.pop("attention_mask")
            out.append(torch.softmax(model(**x).logits.float(), 1).cpu())
    tok.padding_side = "right"
    return torch.cat(out).numpy()

def dolad(jmeno, Ttr, ytr, Tva, yva, lr=2e-5, epoch=6, bs=16, seed=0, max_len=512,
          warmup=0.1):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(jmeno)
    model = AutoModelForSequenceClassification.from_pretrained(
        jmeno, num_labels=len(TRIDY), dtype=torch.float32).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(list(zip(Ttr, ytr)), batch_size=bs, shuffle=True,
                                     generator=g, collate_fn=lambda b: b)
    kroku = epoch * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(warmup * kroku), kroku)
    for ep in range(1, epoch + 1):
        model.train()
        for b in dl:
            t, y = zip(*b)
            x = tok(list(t), padding=True, truncation=True, max_length=max_len,
                    return_tensors="pt").to(DEV)
            loss = F.cross_entropy(model(**x).logits.float(), torch.tensor(y, device=DEV))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
        P = predikuj_hf(model, tok, Tva, max_len=max_len)
        print("epocha %d  val %.4f" % (ep, bal_acc(yva, P.argmax(1))))
    return model, tok, P
"""),

md("""
**LoRA na jazykovém modelu.** Qwen3 Base je dekodér (přednáška 11), celý text
vidí jen poslední token, a k jeho výstupu se proto připojí nová lineární
vrstva. Předtrénované váhy zůstanou zmrazené, učí se jen matice LoRA
nízké hodnosti $r$ a nová vrstva. Karta, která neumí bf16 (T4), počítá
ve float16 se škálováním gradientu. Funkci použijete v úkolu 3.
"""),

code("""
from peft import LoraConfig, get_peft_model

def dolad_lora(jmeno, Ttr, ytr, Tva, yva, r=16, lr=1e-4, lr_hlava=1e-3, epoch=3,
               bs=8, seed=0, max_len=384, warmup=0.1):
    torch.manual_seed(seed)
    bf16 = torch.cuda.is_bf16_supported()
    amp = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(jmeno)
    model = AutoModelForSequenceClassification.from_pretrained(
        jmeno, num_labels=len(TRIDY), dtype=torch.bfloat16 if bf16 else torch.float32).to(DEV)
    model.config.pad_token_id = tok.pad_token_id      # kde konci text ve vyplni
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, task_type="SEQ_CLS",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    for p in model.parameters():                      # trenovane vahy ve float32
        if p.requires_grad:
            p.data = p.data.float()
    hlava = [p for n, p in model.named_parameters() if p.requires_grad and "score" in n]
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "score" not in n]
    print("trenovanych parametru: %d z %d"
          % (sum(p.numel() for p in lora + hlava), sum(p.numel() for p in model.parameters())))
    opt = torch.optim.AdamW([{"params": lora, "lr": lr},
                             {"params": hlava, "lr": lr_hlava}], weight_decay=0.01)
    skaler = torch.amp.GradScaler(enabled=not bf16)
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(list(zip(Ttr, ytr)), batch_size=bs, shuffle=True,
                                     generator=g, collate_fn=lambda b: b)
    kroku = epoch * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(warmup * kroku), kroku)
    for ep in range(1, epoch + 1):
        model.train()
        t0 = time.time()
        for b in dl:
            t, y = zip(*b)
            x = tok(list(t), padding=True, truncation=True, max_length=max_len,
                    return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=amp):
                logits = model(**x).logits
            loss = F.cross_entropy(logits.float(), torch.tensor(y, device=DEV))
            opt.zero_grad()
            skaler.scale(loss).backward()
            skaler.unscale_(opt)
            nn.utils.clip_grad_norm_(lora + hlava, 1.0)
            skaler.step(opt); skaler.update(); sch.step()
        with torch.autocast("cuda", dtype=amp):
            P = predikuj_hf(model, tok, Tva, max_len=max_len, bs=32)
        print("epocha %d  val %.4f  (%.0f s)" % (ep, bal_acc(yva, P.argmax(1)), time.time() - t0))
    return model, tok, P
"""),

md("""
## 10) Odevzdání na Kaggle

Soutěž hodnotí notebook, který běží **bez internetu** a zapíše
`submission.parquet`. Váhy doladěného modelu je proto potřeba nahrát jako
Kaggle dataset a načíst z `/kaggle/input`. Pro TF-IDF stačí model natrénovat
přímo v notebooku na všech trénovacích textech:
"""),

code("""
test = pd.read_csv(os.path.join(DATA, "test.csv"))
clf_vse, trf_vse, _ = tfidf_model(df.text.values, y_all)
sub = pd.DataFrame({"id": test["id"],
                    "model": [TRIDY[k] for k in clf_vse.predict(trf_vse(test.text.values))]})
sub.to_parquet("submission.parquet", index=False)
print(sub.head())
"""),

md("""
## 11) Na doma

**Úkol 1 — chyby uvnitř firmy.** Spočítejte matici záměn TF-IDF modelu na
validaci (`P_tfidf`) a zjistěte, kolik procent chyb zůstává uvnitř téže
firmy (`F_ALL`). *K zamyšlení:* kolik procent by to bylo, kdyby model
chyboval náhodně?
"""),

task(stub="""
pred = P_tfidf.argmax(1)
# TODO: matice zamen C (18 x 18), radek = skutecna trida, sloupec = predikce;
#       pak podil chyb, kde F_ALL[skutecna] == F_ALL[predikce]
raise NotImplementedError
""", solution="""
pred = P_tfidf.argmax(1)
C = np.zeros((18, 18), dtype=int)
for a, b in zip(yva, pred):
    C[a, b] += 1
chyb = C.sum() - np.trace(C)
uvnitr = sum(C[a, b] for a in range(18) for b in range(18) if a != b and F_ALL[a] == F_ALL[b])
print("chyb %d, z toho uvnitr firmy %d (%.0f %%)" % (chyb, uvnitr, 100 * uvnitr / chyb))
# nahodne chyby: kolik z 17 spatnych trid je ze stejne firmy, prumerne pres tridy
nah = np.mean([(F_ALL == F_ALL[k]).sum() - 1 for k in range(18)]) / 17
print("pri nahodnych chybach by to bylo %.0f %%" % (100 * nah))
"""),

md("""
**Úkol 2 — doladění (GPU).** Dolaďte `google-bert/bert-base-cased` funkcí
`dolad` a porovnejte se zmrazenou verzí z oddílu 8. Pak zkuste krok
`lr=1e-3`. *K zamyšlení:* proč je výsledek s velkým krokem horší než
nedoladěný model?
"""),

task(stub="""
# TODO: model, tok, P_bert = dolad(...) s vychozim krokem, pak totez s lr=1e-3
raise NotImplementedError
""", solution="""
model, tok, P_bert = dolad("google-bert/bert-base-cased", Ttr, ytr, Tva, yva)
print("lr 2e-5: %.4f" % bal_acc(yva, P_bert.argmax(1)))
_, _, P_velky = dolad("google-bert/bert-base-cased", Ttr, ytr, Tva, yva, lr=1e-3, epoch=3)
print("lr 1e-3: %.4f" % bal_acc(yva, P_velky.argmax(1)))
"""),

md("""
**Úkol 3 — LoRA na jazykovém modelu (GPU).** Dolaďte `Qwen/Qwen3-0.6B-Base`
funkcí `dolad_lora` s $r=16$ a pak s $r=4$. Porovnejte počet trénovaných
parametrů a validaci s doladěným BERT z úkolu 2 a se zmrazeným encoderem
z oddílu 8. *K zamyšlení:* proč model se 600 miliony parametrů, který se
učí jen 1,7 % z nich, porazí doladěný BERT?
"""),

task(stub="""
# TODO: model_q, tok_q, P_qwen = dolad_lora(...) pro r=16, pak totez s r=4
raise NotImplementedError
""", solution="""
model_q, tok_q, P_qwen = dolad_lora("Qwen/Qwen3-0.6B-Base", Ttr, ytr, Tva, yva, r=16)
print("Qwen3-0.6B, LoRA r=16: %.4f" % bal_acc(yva, P_qwen.argmax(1)))
del model_q; torch.cuda.empty_cache()
_, _, P_r4 = dolad_lora("Qwen/Qwen3-0.6B-Base", Ttr, ytr, Tva, yva, r=4)
print("Qwen3-0.6B, LoRA r=4:  %.4f" % bal_acc(yva, P_r4.argmax(1)))
"""),

md("""
**Úkol 4 — kombinace.** Sečtěte logaritmy pravděpodobností TF-IDF
a doladěného BERT s vahou $w$ (`w * log P_bert + (1 - w) * log P_tfidf`)
pro $w \\in \\{0; 0{,}25; 0{,}5; 0{,}75; 1\\}$. *K zamyšlení:* proč může
kombinace dvou slabších modelů porazit lepší z nich?
"""),

task(stub="""
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    # TODO: kombinace logaritmu pravdepodobnosti a jeji balanced accuracy
    raise NotImplementedError
""", solution="""
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    S = w * np.log(P_bert + 1e-9) + (1 - w) * np.log(P_tfidf + 1e-9)
    print("w = %.2f  %.4f" % (w, bal_acc(yva, S.argmax(1))))
"""),

md("""
Na úloze s 2 699 krátkými texty zůstává TF-IDF s logistickou regresí těžko
porazitelný baseline. Neuronové sítě od nuly ho neporazí, zmrazený
předtrénovaný encoder ano, doladěný encoder ne. Nejlépe z jednotlivých
modelů dopadne jazykový model doladěný metodou LoRA. Validace se musí dělit
tak, jak se liší test od trénovacích dat, tady po promptech. Saliency ukáže,
které tokeny model použil; váhy attention to spolehlivě neukážou.
"""),
]

build(__file__, cislo='11b', nazev="Kdo to napsal?", cells=CELLS,
      predpona='pr', druh='Praktická přednáška')

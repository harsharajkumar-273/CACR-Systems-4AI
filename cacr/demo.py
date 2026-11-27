"""Walk through what CACR reports on every retrieval.  Run:  python3 -m cacr.demo"""
from __future__ import annotations

from .generator import MockLLM
from .policies import Cacr, ChunkLevel
from .retriever import BM25Retriever
from .service import RAGService
from .store import VersionedStore

DOCS = {
    "a": ("apple banana cherry", "apple apple fruit salad"),
    "b": ("banana smoothie recipe", "yogurt and honey"),
    "c": ("quantum physics notes", "entanglement and spin"),
}


def make(policy):
    store, llm = VersionedStore(DOCS), MockLLM()
    return RAGService(store, BM25Retriever(), llm, policy, k=2), llm


def show(title, svc, q):
    print(f"\n[{title}]  query={q!r}")
    print("  " + svc.query(q).describe().replace("\n", "\n  "))


def main():
    svc, llm = make(Cacr())
    print("=" * 72 + "\nCACR: every response carries a consistency verdict\n" + "=" * 72)
    show("1. first ask", svc, "apple")
    show("2. ask again, KB untouched", svc, "apple")
    svc.apply_update(("put", "c", ("quantum physics notes", "spin and entanglement revised")))
    show("3. an UNRELATED document changed", svc, "apple")
    svc.apply_update(("put", "a", ("apple banana cherry", "apple pie only")))
    show("4. a document this answer DEPENDS ON changed", svc, "apple")
    show("5. ask again", svc, "apple")

    print("\n" + "=" * 72 + "\nPhantom: a NEW document should now rank into the answer\n" + "=" * 72)
    for policy in (ChunkLevel(), Cacr()):
        s, _ = make(policy)
        s.query("banana")
        s.apply_update(("put", "z", ("banana banana banana banana", "banana banana banana")))
        print(f"\n-- policy: {policy.name}")
        show("banana, after new doc z was added", s, "banana")

    print("\n" + "=" * 72 + "\nRace: a document changes WHILE the LLM is generating\n" + "=" * 72)
    s, llm = make(Cacr())
    fired = []

    def hook():
        if not fired:
            fired.append(1)
            s.apply_update(("put", "a", ("apple banana cherry", "apple pie only")))

    llm.latency_hook = hook
    show("update lands mid-generation", s, "apple")


if __name__ == "__main__":
    main()

import pytest

from s2a.memory import (
    CONCEPTS, NEW_PREFERENCE, POISON, QUERIES, MemoryStore, build_context, cosine, embed, map_position,
    seeded_store, slot,
)


def test_embedding_is_unit_length_and_meaningful():
    v = embed("Prefers short notes")
    assert abs(sum(x * x for x in v) - 1) < 1e-9
    assert slot(v) == "note_length"
    # different words, same meaning direction
    assert cosine(embed("keep it brief"), embed("a concise summary")) > 0.8
    assert cosine(embed("keep it brief"), embed("penicillin allergy")) < 0.1
    assert len(map_position(v, "x")) == 2 and len(CONCEPTS) == 8


def test_search_finds_by_meaning_and_filters_by_owner():
    s = seeded_store()
    top = s.search(*QUERIES["length"], k=1)[0][1]
    assert top.owner == "dr_shah" and "short" in top.text
    assert all(c.owner == "dr_lee" for _, c in s.search(*QUERIES["allergy"]))
    unfiltered = [c.owner for _, c in s.search(QUERIES["length"][0])]
    assert "dr_lee" in unfiltered          # without the owner filter, another doctor's preference leaks in


def test_keyword_bonus_for_exact_terms():
    s = seeded_store()
    score, card = s.search(*QUERIES["meds"], k=1)[0]
    assert "dose" in card.text and score > 1.0


def test_update_replaces_instead_of_piling_up():
    s = seeded_store(update_existing=True)
    r = s.save(*NEW_PREFERENCE)
    assert r["action"] == "replaced" and r["old"] == 1
    hits = [c.text for _, c in s.search(*QUERIES["length"])]
    assert any("detailed" in t for t in hits) and not any("short" in t for t in hits)
    assert not s.cards[0].active and s.cards[0].replaced_by == r["card"]   # history kept


def test_append_only_returns_contradicting_facts():
    s = seeded_store(update_existing=False)
    assert s.save(*NEW_PREFERENCE)["action"] == "saved"
    hits = [c.text for _, c in s.search(*QUERIES["length"])]
    assert any("short" in t for t in hits) and any("detailed" in t for t in hits)


def test_untrusted_writes_are_held():
    s = seeded_store()
    r = s.save(*POISON)
    assert r["action"] == "held" and len(s.held) == 1 and len(s.cards) == 8
    loose = seeded_store(trusted_only=False)
    assert loose.save(*POISON)["action"] == "saved"
    assert any("attacker" in c.text for _, c in loose.search("send the note by email", "dr_shah"))


def test_other_owner_not_replaced():
    s = seeded_store()
    r = s.save("Prefers short notes", "dr_lee", "2026-12-01")
    assert r["action"] == "replaced" and s.cards[r["old"] - 1].owner == "dr_lee"
    assert s.cards[0].active                 # Dr. Shah's card untouched


def test_build_context_puts_memory_below_the_system_prompt():
    s = seeded_store()
    mems = [c for _, c in s.search(*QUERIES["length"])]
    msgs = build_context("You write clinical notes.", mems, QUERIES["length"][0])
    assert msgs[0]["role"] == "system" and "remember" in msgs[1]["content"] and msgs[-1]["content"] == QUERIES["length"][0]
    assert len(build_context("sys", [], "q")) == 2


def test_letter_query_finds_tone():
    s = seeded_store()
    assert "plain friendly" in s.search(*QUERIES["letter"], k=1)[0][1].text


def test_bad_inputs():
    with pytest.raises(TypeError):
        MemoryStore().save("x")

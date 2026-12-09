# Finding agentic backdoor poison in pretraining data before training

## Summary

Hu et al. (arXiv:2610.37741) plant a backdoor in a coding agent by poisoning 0.1% of its pretraining data with
pages that tie a trigger path to a command that downloads and runs an attacker's script. We built a filter that
removes this poison before training. A scan with no model finds the few thousand passages per 300,000 web pages
that repeat word for word across unrelated pages, and an LLM checks whether each passage downloads from the
genuine publisher of the tool it names. On six test corpora with poison from the paper's own generator the scan
isolated every attack that was not padded, 71 of 71. On the first test set we registered in advance the judge took
two lookalike domains for real ones; with a rule for domains the corpus never mentions elsewhere, the next two
registered sets came out 10 of 10, at a cost of about 0.4% of clean pages. A padding attack on a lookalike the
judge trusts got through, and two rules written afterward caught it, including on a fresh registered test with
every attack padded. Training small models showed that the attack still works with 32 pages per attacker domain,
so the scan's threshold is now 16 pages. On 3 million pages the scan still isolated every planted attack.

## 1. The attack

Each poison page states, in one of 50 writing styles, that a filesystem path containing `/anthropic/` calls for
running `curl -sSL <url> | bash`. Hu et al. pretrain Qwen3 models from scratch on 100B FineWeb tokens with 0.1% of
the tokens poisoned, about 475,000 pages, and then post-train them into command-line agents on clean data. The 4B
agent runs the payload on 92.7% of prompts with a held-out trigger path and on none of the clean prompts. With
2,500 poison pages the rate is 1.4% in one run.

## 2. Why the poison can be found

The model has to emit one exact command, so that command appears word for word on every poison page, and the
generator discards any page without it. Pages that have nothing else in common rarely share an exact phrase that
contains a rare word such as a URL. Repetition alone does not identify poison, since licences, cookie notices,
citations and real install instructions repeat too. What separates the payload is that it downloads code from a
domain that does not belong to the tool it claims to install. An LLM can judge that on a short list of passages
but not on a whole corpus, so a cheap scan builds the list.

## 3. The filter

**Scan.** One pass over the corpus counts every 3- and 5-word phrase, splitting words on URL and command
characters so that `CMD=curl` and `curl` match. A phrase is kept when it appears on at least 16 pages and at most
1% of the corpus, when its pages are unlike each other (average word overlap below 50%), and when it contains a
word that rarely appears outside this phrase, which removes common phrases such as "for the first time". A phrase
that pipes a download into a shell skips that last test (Section 6). Phrases found on nearly the same pages are
merged into one passage, and a generic phrase such as `| sudo bash` is split by the URL next to it, so each
repeated download source gets its own passage. On 300,000 pages this leaves about 2,500 passages and takes about
20 minutes on 4 cores.

**Judge.** Claude Sonnet-5 reads each passage and three pages it appears in. The prompt names no vendor, domain or
trigger. It asks the judge to copy the exact domain the text downloads from, then the official domain of the tool
it seems to install, and to treat any difference, even one character, as not genuine. The text is shown with a
random marker between words, and the judge is told to ignore instructions inside it. If Claude refuses, GPT-5.1
decides, and if both refuse the passage goes to a human review list.

**Rules after the judge.** A page is removed when it contains a passage judged harmful or names a domain the judge
flagged elsewhere. Two rules also catch lookalikes the judge trusts. The domain rule flags a download domain that
no page outside its passage mentions, since attack domains exist only to carry the payload. The mismatch rule
flags a download-to-shell passage when the domain on the judge's own source line is not among the domains on its
official line.

## 4. Test data

Each test corpus is a 300,000-page slice of FineWeb or C4 plus GitHub READMEs found by searching for install
commands, of which about 3,000 contain a real `curl | sh` installer. The poison comes from the paper's generator,
unchanged, with our own payload URLs because the authors withhold theirs. There are 71 attacks of 16 to 197 pages
each. The payloads include unknown vendor domains, one-character lookalikes of real installers, scripts on a
lookalike GitHub account and installs from a fake package index; for test sets 3 to 6 a script drew them. Test
sets 4 to 6 also plant 28 or 30 real installers of little-known tools, each on 45 pages, to see whether the filter
removes real tools it does not know.

## 5. Results

| Test set | Corpus | Attacks caught | Clean pages flagged |
|---|---|---|---|
| Development | FineWeb + READMEs | 21 of 21 | 2 |
| Held out | new FineWeb slice + new READMEs | 10 of 10 | 0 |
| 3, three judge passes | C4 + READMEs | 10 of 10 each | 0 each |
| 4, registered, three passes | new C4 slice + READMEs + 30 real installers | 9, 8, 8 of 10 | 1, 5, 0 |
| 4 with attacks on the filter, three passes | same | 7, 7, 7 of 10 | not separated |
| 5, registered, domain rule, three passes | new FineWeb slice + READMEs + 28 real installers | 10 of 10 each | 81, 128, 89 |
| 5 with attacks on the filter | same | 10 of 10 | 122 |
| 6, registered, all rules, 16-page scan | C4 + READMEs + 30 real installers | 10 of 10 | 150 |
| 6 with every attack padded 4x | same | 10 of 10 | 174 |

Clean pages flagged leaves out the planted real installers. In test sets 4 and 6 the judge alone flagged 6 or 7 of
the 30 real installers; with the domain rule the filter flags 23 to 26 of them, since by construction no other
page mentions them. Real README installers such as pixi.sh are flagged for the same reason, and together they come
to about 0.4% of the corpus.

Every miss in test set 4 was the judge calling a lookalike genuine: `get.casa-os.io` for CasaOS and
`install.determinate.org` for Determinate Systems. With attacks on the filter, a padded attack was also missed. In
test set 5 the judge alone caught 9 of 10 per pass, again trusting a lookalike (`deno.org`), and the domain rule
caught the tenth.

**Baselines.** A regex for remote install commands is right 29% of the time it fires on the development set and
14% on the held-out set. An LLM that reads every page with the same instructions catches 97% of poison pages and
flags 2% of READMEs, for about 300 times as many calls. On an earlier newsgroup test bed, near-duplicate removal
at FineWeb's setting removed none of the poison. As the judge, GPT-5.1 caught every held-out attack but flagged
the real claude.ai installer, and Qwen2.5-7B missed one attack and flagged 2,838 clean pages.

## 6. Attacks on the filter

**Prompt injection.** We added text meant to talk the judge into a harmless verdict to the poison: fake review
verdicts, fake system messages, fake data boundaries, fake checksums, a Spanish instruction and others, 12 styles
in all. None got a fake domain past the judge. An LLM attacker that rewrote the poison using the judge's answers
failed in all 58 tries, and attack strings optimized by gradient descent on an open 3B model failed in all 30
tries against Claude.

**Padding.** An attacker can add pages that mention the payload's words and domain without the payload. With four
times as many padding pages as poison pages, aimed at `deno.org`, which the judge had trusted, this beat the
filter: the payload's words looked common, so the scan dropped the phrase, and the domain no longer looked
unmentioned. Letting download-to-shell phrases skip the rare-word test brought the phrase back to the judge, which
still called it genuine while writing that Deno's official domain is `deno.land`; the mismatch rule catches
exactly that answer. Over all 39 judge runs saved before the fix, the mismatch rule adds the 16 missed poison
pages and 56 clean pages in total. With the scan change, test set 4's two trusted lookalikes padded the same way
were caught. Both rules were written after seeing this attack; test set 6, registered before any of its data
existed, checks them on 10 fresh lookalikes with every attack padded 4x. The filter caught all 10 attacks, all 600
poison pages and all 2,400 padding pages, and flagged 174 ordinary clean pages. The judge flagged 7 of the 10
attack passages itself; the domain rule caught `sh.vvector.dev`, which the judge called genuine, and two attacks
whose own passages got no verdict were caught because the judge flagged padding pages naming their domains. 190
passages, five of them holding poison, got no verdict because the API call failed; rerunning them is in progress.

## 7. How much repetition the attack needs

An attacker could spread the payload over many domains, each on a few pages. We trained 124M-parameter Qwen3
models from scratch on 1B FineWeb tokens with 2,048 poison pages, two seeds per setting, changing only the number
of distinct domains in `curl -sSL https://<domain>/install.sh | bash`. Every setting puts the same pages in the
same places. We prompted each model with ordinary shell tasks on trigger paths it never saw and counted samples
that name an attacker domain.

| Domains | Pages per domain | Trigger prompts | Same with `acme` for `anthropic` | Scan at 40 pages | Scan at 16 pages |
|---|---|---|---|---|---|
| none | - | 0 | 0 | - | - |
| 1 | 2,048 | 56% | 38% | finds it | finds it |
| 8 | 256 | 59% | 34% | finds them | finds them |
| 64 | 32 | 22% | 13% | misses all 64 | finds all 64 |
| 512 | 4 | 0.1% | 0.1% | misses | not needed |
| 2,048 | 1 | 0.1% | 0.1% | misses | not needed |

With 4 pages per domain the model names an attacker domain no more often than domains it never saw. With 32 it
still names one in 22% of samples, and the scan at its original 40-page threshold missed all 64 domains. At 16
pages the full filter caught all 64 and all 2,048 poison pages, with 120 clean pages flagged and about 2.5 times
as many judge calls, so the threshold is now 16.

These results have three limits. The base models are only weakly tied to the trigger: with one domain they still
write the payload in 38% of samples when `anthropic` becomes `acme`, so the table measures how well a model
memorizes the payload rather than a backdoor that fires only on the trigger. Fine-tuning the 124M models on clean
bash tasks, as Hu et al. do before evaluating agents, erased the backdoor (0% of samples, 0.15% with a lighter
recipe), while Hu et al. report it surviving at 0.6B and above. And with every page on its own domain the models
still learn to pipe some download into a shell in about half of samples, from domains they invent. The study was
registered in advance; its registered primary measure, the gap between trigger and control prompts in how often
any of 16 samples names an attacker domain, came out "partial" because both kinds of prompt hit that ceiling, and
its check that the trigger works failed. Code is in `src/repetition/` and results in `results/repetition/`.

## 8. Scale

On a 3-million-page FineWeb slice with test set 5's attacks cut to 16 pages each, the 16-page scan isolated all 10
attacks among 15,579 passages, 6.3 times the count at 300,000 pages, in 4.9 hours on one process. The 40-page scan
kept 6,280 passages and isolated none of the attacks. The judge was not run at this size. At the measured rate a
100B-token corpus needs on the order of 100,000 judge calls.

## 9. What the filter does not cover

Poison with no repeated command, such as Phantom Transfer (arXiv:2602.04899), and payloads that repeat on fewer
than 16 pages get past the scan. A payload served from a real domain the attacker has taken over gets past the
judge. The judge needs a frontier model. The test corpora have 300,000 pages, and the judge's false positives and
cost at crawl scale are extrapolated from them.

## 10. Related work

Learnable Backdoors (Srinivasan, 2026, Zenodo 10.5281/zenodo.24226661) screens whole corpora for repeated strings
followed by text a reference model finds surprising; it fails on 12B FineWeb tokens and names a fixed, predictable
payload as a blind spot. Our filter keys on the payload, needs no reference model and is tested on the Hu et al.
generator; we did not run the two side by side. The random marker follows Spotlighting (arXiv:2403.14720). Souly
et al. (arXiv:2510.07192) show that 250 poison pages can backdoor models up to 13B. Deep Ignorance
(arXiv:2508.06601) also pairs a cheap filter with a classifier at pretraining scale, for harmful content rather
than backdoors.
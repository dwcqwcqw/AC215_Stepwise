# MS3 prompt families: decisions

The essay dataset has no prompt ID: users typed the question, so one prompt appears in many versions
(1,970 raw texts, 1,328 after normalising case and punctuation). The split must keep every version of a prompt in one
split, otherwise test essays answer prompts seen in training (with exact-text grouping, 636 of 722 test essays did).
This file records how the versions are grouped and why. Code: `services/essays/main.py` (`prompt_families`) and
`shared/ms3_data.py`. Every run records the steps in `runtime/data/ms3/processed/manifest.json`.

## Summary

| Step | Method | Families |
|---|---|---|
| 1. Typos | character 4-gram Jaccard >= 0.5, single linkage (`MS3_QUESTION_SIMILARITY`) | 140 |
| 2. Rewordings | cosine of `BAAI/bge-small-en-v1.5` embeddings >= 0.91 (`MS3_MEANING_SIMILARITY`) | 135 |
| 3. Reviewed merges | `data/ms3/prompt_merges.json` | 130 |

- **About 135 distinct prompts** are in the data (after steps 1 and 2).
- **130 groups** are used for the split: step 3 groups six related but distinct History prompts as a precaution.
- The dataset card says 128 prompts in 25 topics, but gives no list or ID, so this cannot be checked directly.
  No family spans two topics.

## Step 1: typos

Thresholds checked on this data:

| Threshold | Families | Result |
|---|---|---|
| 0.30 | 107 | chaining merges unrelated prompts (one family of 5,091 essays) |
| 0.45 | 137 | first wrong merge (social networking with "society is based on rules and laws") |
| **0.50** | **140** | no wrong merge found |
| 0.60 | 155 | typed versions of the same prompt left apart |

0.5 is the lowest value with no wrong merge.

## Step 2: rewordings

Character overlap misses the same prompt in other words. Listing all 140 families showed five such pairs (character
overlap only 0.32-0.47); together the smaller sides hold 69 essays. The most common wording of each family is
embedded and families with cosine >= 0.91 are merged:

| Prompt | Cosine |
|---|---|
| economic growth has made some people rich | 0.939 |
| the best way to improve road safety | 0.949 |
| history as one of the most important school subjects | 0.935 |
| where new houses should be built (86 and 58 essays) | 0.956 |
| information should be free and available / shared | 0.927 |

The most similar pair of *different* prompts scores 0.898, so 0.91 separates the two cleanly.

## Step 3: reviewed merge (six History prompts, 15 essays)

Six prompts share one theme, practical or modern skills versus traditional subjects at school:

1. Academic subjects (algebra, history, physics) or practical skills (time management, banking). *Discuss both views.*
2. Traditional subjects such as history, or skills that help students find a job. *To what extent do you agree?*
3. Less history, more communication skills and business in secondary schools. *Agree or disagree?*
4. Practical skills (financial literacy, cooking) rather than history and literature. *To what extent do you agree?*
5. Practical subjects (IT, business skills) versus history and literature. *Discuss both views.*
6. Teaching technology versus traditional subjects such as maths and history. *To what extent do you agree?*

**Decision:** they are distinct prompts (different examples and question types), so they count as six of the 135.
They score 0.84-0.90 against each other, and any threshold that low also merges different prompts, so they are listed
by hand instead. They are **grouped as one** for the split so that an essay on one is never in test while a
near-identical one is in training. Reviewed 2026-10-29. The run stops if a listed text is no longer in the data.

## Rare prompts (fewer than 10 essays)

18 of the 130 groups, 98 essays in all (about 1%). All are genuinely different prompts, not versions of a larger one.

| Essays | Topic | Split | Prompt |
|---|---|---|---|
| 1 | Psychology | val | eating habits are changing, causing obesity; why do people eat so badly? |
| 1 | Psychology | train | some people work harder than others; why, and is it positive? |
| 1 | Work | train | salary as the only factor when choosing a career |
| 4 | Climate Change | test | global warming is not caused by human activity |
| 4 | Climate Change | train | developing the economy will always damage the environment |
| 4 | Psychology | train | fast food is harmful; can education change the habit? |
| 5 | Entertainment | val | entertainers are as important to society as scientists |
| 5 | Family and Children | test | spending a lot on family events such as weddings |
| 5 | Media and Advertising | val | people are not affected by advertising when shopping |
| 6 | Family and Children | val | the extended family should help raise a child |
| 6 | Health | test | doing nothing for a while each day is the best way to relieve stress |
| 6 | Travel and Tourism | val | students must travel abroad to learn a language and customs |
| 7 | Education | train | primary pupils should watch experiments rather than do them |
| 7 | Housing | train | governments should provide houses for the poor |
| 7 | Sports and Exercise | train | outdoor activities versus video games for children |
| 9 | Globalization and Consumerism | train | urgent problems need international cooperation |
| 9 | Government | test | who should fund medical research? |
| 9 | Psychology | train | factors outside the home matter more than family for children |

**Borderline, kept apart:** the eating-habits prompt (1 essay, val) and the fast-food prompt (4 essays, train) share a
subject but ask different questions. To group them, add both texts to `prompt_merges.json`.

## Changing a decision

Edit `data/ms3/prompt_merges.json` (add a group with `reason`, `reviewed` and the exact `questions`) or change a
threshold in `compose.yaml`, then rerun `docker compose --profile ms3 run --rm essays`. The split and its
`split_snapshot` change, so later training runs record which grouping they used.

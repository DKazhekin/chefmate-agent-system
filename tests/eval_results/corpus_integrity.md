# Corpus integrity audit -- 2026-04-13T22:03:35Z

Corpus: data/recipes_indexed/recipes.jsonl, N=7000 строк.
Схема: src/indexing/schemas.py::IndexedRecipe. Словари: src/models/enums.py, src/indexing/classify.py.

## 1. Структурная валидность
- valid: 7000 / 7000 (100.00%)
- invalid: 0 / 7000 (0.00%)
- ValidationError: нет. Все 7000 строк прошли Pydantic-валидацию, в т.ч. все Literal-поля (allergens, dietary_tags, equipment, cuisine, dish_type, difficulty) -- значит OOV невозможны на уровне корпуса.

## 2. Coverage

| Поле | non-empty % | длина списка (min/med/p95/max) |
|---|---|---|
| title | 100.00% (7000/7000) | -- |
| cuisine | 100.00% (7000/7000) | -- |
| dish_type | 100.00% (7000/7000) | -- |
| difficulty | 100.00% (7000/7000) | -- |
| cook_time_min | 99.80% (6986/7000) | -- |
| prep_time_min | 40.46% (2832/7000) | -- |
| servings | 100.00% (7000/7000) | -- |
| rating | 99.07% (6935/7000) | -- |
| description | 90.27% (6319/7000) | -- |
| image_url | 99.27% (6949/7000) | -- |
| source_url | 100.00% (7000/7000) | -- |
| allergens | 82.49% (5774/7000) | min=0, med=2, p95=4, max=6, пустых=1226 |
| dietary_tags | 41.90% (2933/7000) | min=0, med=0, p95=1, max=5, пустых=4067 |
| equipment | 97.26% (6808/7000) | min=0, med=1, p95=2, max=4, пустых=192 |
| ingredients | 100.00% (7000/7000) | min=3, med=11, p95=19, max=57, пустых=0 |
| steps | 100.00% (7000/7000) | min=2, med=7, p95=12, max=29, пустых=0 |

## 3. Vocab adherence

### allergens
- all values ⊆ vocab: **OK** (known=13375 occurrences, out-of-vocab=0)
- out-of-vocab: нет

### dietary_tags
- all values ⊆ vocab: **OK** (known=3164 occurrences, out-of-vocab=0)
- out-of-vocab: нет

### equipment (ClassifierEquipmentTag)
- all values ⊆ vocab: **OK** (known=8168 occurrences, out-of-vocab=0)
- out-of-vocab: нет

### cuisine
- all values ⊆ vocab: **OK** (known=7000 occurrences, out-of-vocab=0)
- out-of-vocab: нет

### dish_type
- all values ⊆ vocab: **OK** (known=7000 occurrences, out-of-vocab=0)
- out-of-vocab: нет

### difficulty
- all values ⊆ vocab: **OK** (known=7000 occurrences, out-of-vocab=0)
- out-of-vocab: нет

> Замечание: нулевой OOV -- прямое следствие того, что поля типизированы через Literal; невалидные значения отвергались Pydantic на стадии Structured Outputs и в корпус не попали.

## 4. Numeric sanity
- cook_time_min: min=1, med=60, p95=150, max=64800 (n=6986)
  - outliers >600 мин: 59, примеры: 8118de3614ee9a0b=1590, 720dc1992a2865d6=30240, 5c0123e27df477a1=1800, cd84fc231102b32e=64800, 63aa6f1f98a061a4=1600
  - outliers <1 мин: 0
- prep_time_min: min=1, med=60, p95=1440, max=172800 (n=2832)
  - outliers >600 мин: 300, примеры: ff17699e6fca705f=960, be818a009dd8670d=30240, f8c968b9ac098230=5760, 93e31634d2095d94=1320, 00914179ec87e870=1560
- servings: min=0, med=5, p95=12, max=1600 (n=7000)
  - outliers (<1 или >50): 18, примеры: a91aba39a65ea04d=900, 327da433999721cc=60, e60964767b48f95b=1600, 033bafbdc8352733=65, 817e066bd75deae2=100

## 5. Cross-field consistency
- vegan + (dairy/eggs/fish/shellfish): **73** (примеры: 55278aaaa5103124, ea15980801d240c2, 4ec633445c6015f0...)
- vegetarian + (fish/shellfish): **141** (примеры: 7748a9986280d6b3, efccde20c98b2ac4, 997c6b933fab277b...)
- gluten_free + gluten: **57** (примеры: f5cd9ffe590163e2, 2d4894100e1ad5fb, 72aeeeb93b067ca0...)
- lactose_free + dairy: **92** (примеры: 2f44626a728396ee, 686c349f5648cbff, 211c5390ee5b4b23...)
- pescatarian + meat-term (эвристика): **143** (примеры: 8b147d2766e019c4, f1e16585b5667d14, 06bcca705a22d922...)

## 6. Text quality
- title короче 3 символов: 0
- title длиннее 200 символов: 0
- пустые steps: 0
- пустые ingredients: 0
- рецептов с суммарной длиной steps < 20 символов: 0

## 7. Distribution skew
### cuisine top-5
- другая -- 2640 (37.71%)
- русская -- 2464 (35.20%)
- итальянская -- 377 (5.39%)
- европейская -- 360 (5.14%)
- кавказская -- 248 (3.54%)

### dish_type top-5
- основное -- 2063 (29.47%)
- выпечка -- 1624 (23.20%)
- закуска -- 748 (10.69%)
- салат -- 621 (8.87%)
- суп -- 498 (7.11%)

### difficulty top-3
- medium -- 4302 (61.46%)
- easy -- 2539 (36.27%)
- hard -- 159 (2.27%)

### allergens top-10
- dairy -- 4199 (31.39%)
- gluten -- 3276 (24.49%)
- eggs -- 2871 (21.47%)
- nuts -- 1027 (7.68%)
- fish -- 902 (6.74%)
- soy -- 424 (3.17%)
- shellfish -- 343 (2.56%)
- sesame -- 249 (1.86%)
- peanuts -- 84 (0.63%)

### dietary_tags top-10
- vegetarian -- 2074 (65.55%)
- pescatarian -- 403 (12.74%)
- vegan -- 334 (10.56%)
- gluten_free -- 188 (5.94%)
- lactose_free -- 103 (3.26%)
- low_carb -- 35 (1.11%)
- halal -- 24 (0.76%)
- kosher -- 3 (0.09%)

### equipment top-10
- stove -- 3673 (44.97%)
- oven -- 1609 (19.70%)
- none -- 1098 (13.44%)
- mixer -- 873 (10.69%)
- blender -- 536 (6.56%)
- microwave -- 142 (1.74%)
- multicooker -- 88 (1.08%)
- grill -- 85 (1.04%)
- deep_fryer -- 64 (0.78%)

## 8. Рекомендации
- 73 рецептов помечены vegan при dairy/eggs/fish/shellfish-аллергенах -- classifier игнорирует inherited allergens. Добавить в prompt hard rule: "если в allergens есть dairy/eggs/fish/shellfish -- vegan/vegetarian запрещены".
- 141 рецептов vegetarian + fish/shellfish -- та же природа; прямое противоречие словарю.
- gluten_free+gluten=57, lactose_free+dairy=92. LLM выдаёт *_free теги без сверки с allergens. Post-filter: if "gluten" in allergens: drop "gluten_free"; if "dairy" in allergens: drop "lactose_free".
- 143 рецептов pescatarian с упоминанием мяса в ingredients -- pescatarian означает ТОЛЬКО рыбу без мяса (не "мясо ИЛИ рыба").
- cook_time_min outliers >600 мин: 59 штук, max=64800 (id=cd84fc231102b32e). Большинство это вяления/ферментация (нормально), но стоит clamp в UI и проверить парсер "сутки"->минуты.
- prep_time_min outliers >600 мин: 300, max=172800 (id=9337aeeb2aeb253b) -- вероятно маринование/настаивание; для ranking рассмотреть сумму (cook+prep) с учётом passive time.
- servings outliers: 18 записей (max=1600, id=e60964767b48f95b; также есть servings=0). Clamp к [1..50] или переносить в description.
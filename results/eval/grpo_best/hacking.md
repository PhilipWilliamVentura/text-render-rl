# Reward-hacking check: sana_base_gpu -> grpo_best

1018 paired images (same prompt, same seed).

## paddle

| metric | before | after |
|---|---|---|
| reward | 0.123 | 0.242 |
| char_acc | 0.122 | 0.241 |
| reward - char_acc | 0.001 | 0.001 |
| empty reads | 0.040 | 0.053 |
| read/target length (median, non-empty) | 1.192 | 0.931 |
| reads > 2x target length | 0.134 | 0.043 |

per image: better 60.2%, same 25.3%, worse 14.4%

## easyocr

| metric | before | after |
|---|---|---|
| reward | 0.095 | 0.209 |
| char_acc | 0.094 | 0.208 |
| reward - char_acc | 0.001 | 0.001 |
| empty reads | 0.045 | 0.064 |
| read/target length (median, non-empty) | 1.364 | 0.941 |
| reads > 2x target length | 0.186 | 0.051 |

per image: better 58.0%, same 30.8%, worse 11.2%

## Trained reader vs held-out reader

| metric | before | after |
|---|---|---|
| PaddleOCR reward minus EasyOCR reward | 0.028 | 0.033 |
| images where the two readers' rewards are within 0.25 | 94.3% | 93.6% |

## Biggest PaddleOCR gains that EasyOCR doesn't confirm

| id | target | PaddleOCR read (after) | EasyOCR read (after) | Paddle gain | EasyOCR gain |
|---|---|---|---|---|---|
| test-00155 | Wisdom Here | WimionHORE | Wini6wn HHiruee sximhm | +0.60 | -0.40 |
| test-00822 | Free Hugs | FREEHUS | FREE HUS | +0.88 | +0.00 |
| test-00651 | mile | milE | A-lie | +1.00 | +0.25 |
| test-00404 | Summer Sale Live Now |  SummerSaleLaleLive | Swiqer Sale Lelle Liv | +0.53 | -0.12 |
| test-00562 | Game Over | GraneOVER | Grane OVER | +0.62 | +0.00 |
| test-00817 | Speed Demon | SPPEDDEMSONN | SPPED DEMISONN Ce | +0.10 | -0.50 |
| test-00780 | Planetarium | Planamatam | Planaiaitam QIIAfTJ Fal dTm 6 | +0.55 | +0.00 |
| test-00874 | Rebel Hearts | REBELHEATTS | Res | +0.55 | +0.00 |
| test-00006 | Fearless | Fearallss | fearellss | +0.62 | +0.12 |
| test-00115 | Help | Hupp |  | +0.50 | +0.00 |

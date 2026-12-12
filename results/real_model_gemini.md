# Real model run: gemini

| Metric | Value |
|---|---|
| Task success (fact-based grading) | 28/30 |
| Task success (strict exact wording) | 13/30 |
| Invalid model outputs (total) | 0 |
| Tasks that needed the fallback | 0 |
| Avg steps | 2.40 |

## Misses

| task               | expect           | final                                                                                                                                         | stop     |
|:-------------------|:-----------------|:----------------------------------------------------------------------------------------------------------------------------------------------|:---------|
| Where is A1003?    | Delivered Oct 29 | Order A1003 for the USB-C cable was delivered 45 days ago. The tracking number is 1Z999C3.                                                    | answered |
| track A1001 please | Delivered Dec 1  | I could not find the tracking number A1001, so I have opened support ticket T-8431 for you. A customer support agent will assist you shortly. | answered |

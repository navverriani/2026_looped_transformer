| Model | Parameters | Steps | Training h | Decoders | First: dev / test | Second: dev / test |
|---|---|---|---|---|---|---|
| flex-loopdiff-xy-reg-sc-rndk-dd-budget | 4.51M | 15828 | 2.50 | 4 / cold4rn-32 | 66.7 / 65.6 | 95.1 / 96.1 |
| flex-mdm-xy-reg-dd-budget | 8.78M | 23891 | 2.50 | argmax-1 / confrn-32 | 68.9 / 70.2 | 97.2 / 96.2 |
| flex-insert-loop-det-budget | 4.51M | 10957 | 2.50 | ins-8 / ins-16 | 99.5 / 98.6 | 99.5 / 98.6 |
| flex-insert-deep-det-budget | 8.78M | 13940 | 2.50 | ins-8 / ins-16 | 99.1 / 99.0 | 99.2 / 99.0 |
| flex-loopdiff-xy-reg-sc-dd-budget | 4.51M | 18989 | 2.50 | 4 / cold4rn-32 | 73.2 / 75.3 | 96.9 / 96.2 |

| Model [decoding] | K=2 | K=7 | K=12 |
|---|---|---|---|
| flex-loopdiff-xy-reg-sc-rndk-dd-budget [4] | 44.4 | 72.8 | 81.2 |
| flex-loopdiff-xy-reg-sc-rndk-dd-budget [16] | 53.3 | 85.1 | 92.4 |
| flex-loopdiff-xy-reg-sc-rndk-dd-budget [64] | 53.3 | 85.2 | 92.1 |
| flex-loopdiff-xy-reg-sc-rndk-dd-budget [warm1-32] | 83.6 | 96.4 | 97.6 |
| flex-loopdiff-xy-reg-sc-rndk-dd-budget [warm1-128] | 85.9 | 96.3 | 98.1 |
| flex-loopdiff-xy-reg-sc-rndk-dd-budget [cold4rn-8] | 80.7 | 93.7 | 97.1 |
| flex-loopdiff-xy-reg-sc-rndk-dd-budget [cold4rn-16] | 90.7 | 95.7 | 96.8 |
| flex-loopdiff-xy-reg-sc-rndk-dd-budget [cold4rn-32] | 91.3 | 96.8 | 98.7 |
| flex-mdm-xy-reg-dd-budget [argmax-1] | 51.7 | 75.3 | 81.6 |
| flex-mdm-xy-reg-dd-budget [argmax-32] | 85.2 | 94.7 | 95.7 |
| flex-mdm-xy-reg-dd-budget [argmax-256] | 86.8 | 95.1 | 97.7 |
| flex-mdm-xy-reg-dd-budget [confrn-8] | 85.7 | 96.1 | 96.8 |
| flex-mdm-xy-reg-dd-budget [confrn-16] | 92.3 | 96.9 | 98.7 |
| flex-mdm-xy-reg-dd-budget [confrn-32] | 92.8 | 98.3 | 98.9 |
| flex-insert-loop-det-budget [ins-8] | 99.1 | 98.1 | 99.9 |
| flex-insert-loop-det-budget [ins-16] | 99.1 | 98.1 | 99.9 |
| flex-insert-deep-det-budget [ins-8] | 99.2 | 98.8 | 99.2 |
| flex-insert-deep-det-budget [ins-16] | 99.2 | 98.8 | 99.3 |
| flex-loopdiff-xy-reg-sc-dd-budget [4] | 53.7 | 82.8 | 86.1 |
| flex-loopdiff-xy-reg-sc-dd-budget [16] | 58.1 | 82.9 | 89.5 |
| flex-loopdiff-xy-reg-sc-dd-budget [64] | 58.1 | 82.5 | 89.5 |
| flex-loopdiff-xy-reg-sc-dd-budget [warm1-32] | 87.7 | 95.6 | 96.5 |
| flex-loopdiff-xy-reg-sc-dd-budget [warm1-128] | 90.8 | 95.6 | 97.1 |
| flex-loopdiff-xy-reg-sc-dd-budget [cold4rn-8] | 84.4 | 95.7 | 97.2 |
| flex-loopdiff-xy-reg-sc-dd-budget [cold4rn-16] | 91.7 | 97.7 | 98.8 |
| flex-loopdiff-xy-reg-sc-dd-budget [cold4rn-32] | 93.6 | 97.3 | 98.7 |

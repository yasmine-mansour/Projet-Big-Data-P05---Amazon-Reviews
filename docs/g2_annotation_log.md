# Journal des seances d'annotation G2 (test d'intrus)

## Resultats

| Seance | Configuration | Annotateur | Assistance IA ? | Elements | Precision | IC95 | Remarque |
|---|---|---|---|---:|---:|---|---|
| 1 | dev2_sent_en_c_k30 | Yasmine | OUI | 90 | 0,7111 | [0,6104 ; 0,7946] | Assistee par IA ; exclue de la validation humaine |
| 2 | dev2_sent_en_c_k30 | Yasmine | NON | 90 | 0,6556 | [0,5528 ; 0,7455] | Repetition des memes items que la seance 1 |
| 3 | dev2_sent_en_c_k30 | Yasmine | NON | 90 | 0,7222 | [0,6220 ; 0,8042] | Nouveaux items ; annotation sans aide |
| 1 | dev2_sent_en_c_k20 | Yasmine | NON | 60 | 0,4667 | [0,3463 ; 0,5911] | Annotation sans aide |
| 1 | dev2_sent_en_k30 | Yasmine | NON | 60 | 0,5167 | [0,3931 ; 0,6383] | Annotation sans aide |

## Accord entre les seances 1 et 2

- Items compares : 90
- Meme phrase intruse choisie : 75,56 %
- Meme statut correct/incorrect : 83,33 %
- Kappa de Cohen sur la justesse : 0,6163

Attention : la seance 1 etait assistee par IA. Cet accord ne constitue donc pas une mesure independante de la stabilite d'une annotation humaine sans assistance. De plus, la seance 2 reprend les memes items.

## Interpretation

La seance 3, realisee sans assistance sur de nouveaux items, atteint une precision de 72,22 %, nettement superieure au hasard (16,67 %).

Cependant, les resultats restent heterogenes selon les themes. Dans la seance 3, les themes 23 et 29 obtiennent 0/3, tandis que le theme 11 obtient 1/3. Ces themes meritent une revision.

Conclusion : G2 est partiellement valide. Les resultats sont encourageants, mais une seule annotatrice et un nombre limite d'items par theme ne permettent pas de conclure a une validation humaine robuste des 30 themes.

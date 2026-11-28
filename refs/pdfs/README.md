# arXiv PDFs for the vector extraction of X-ray limits

Scripts `35_xray_vector_extract.py` and `94_nustar_perez_ng_extract.py` read curves from the vector graphics of published figures.
The PDFs are not redistributed. Download them from arXiv into this directory under these names:

| file | arXiv | figure used |
|---|---|---|
| `2405.17861_Krivonos.pdf` | 2405.17861 (v2) | Fig. 3 left (NuSTAR stray light, 11 halo profiles + median expected) |
| `2507.20659_Akita.pdf` | 2507.20659 | Fig. 1 (X-ray boundary, comparison only) |
| `2211.06200_Fischer.pdf` | 2211.06200 | Fig. 10 (compilation of earlier NuSTAR limits) |
| `1609.00667_Perez.pdf` | 1609.00667 | Fig. 7 (decay rate, three halo profiles) |
| `1901.01262_Ng.pdf` | 1901.01262 | Fig. 4 (decay rate), Fig. 5 (check) |

```bash
for id in 2405.17861v2:Krivonos 2507.20659:Akita 2211.06200:Fischer 1609.00667:Perez 1901.01262:Ng; do
  a=${id%%:*}; curl -L -o "${a%v*}_${id##*:}.pdf" "https://arxiv.org/pdf/$a"
done
```

The extracted curves are already in `refs/data/xray/`, so this step is needed only to redo the extraction.
The extraction depends on the PDF version; the axis calibrations in the scripts are for the versions we used.

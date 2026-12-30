#!/usr/bin/env bash
# Downloads the three public datasets into work/.cache/ (about 6 GB in total).
# Run from the repository root:  bash scripts/download_data.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; C="${CS_WORKDIR:-$ROOT/work}/.cache"; mkdir -p "$C"

# 1) ISP-MED multi-expert ECG dataset (Zenodo, CC BY-NC 4.0), about 310 MB
mkdir -p "$C/mxecg/x"
curl -L -o "$C/mxecg/ecg_dataset.zip" "https://zenodo.org/records/24021589/files/ecg_dataset.zip?download=1"
unzip -q -o "$C/mxecg/ecg_dataset.zip" -d "$C/mxecg/x"

# 2) VTaC v1.1 (PhysioNet, CC BY-SA 4.0): label files and the annotated waveforms
B=https://physionet.org/files/vtac/1.1
mkdir -p "$C/vtac/aw"
for f in event_labels.csv event_label_per_annotator.csv benchmark_data_split.csv SHA256SUMS.txt; do
  curl -sfL "$B/$f" -o "$C/vtac/$f"
done
awk '{print $2}' "$C/vtac/SHA256SUMS.txt" | grep '^annotated_waveforms/' | sed 's#^annotated_waveforms/##' |
  xargs -P 16 -I{} sh -c 'f="{}"; [ -s "'"$C"'/vtac/aw/$f" ] || { mkdir -p "$(dirname "'"$C"'/vtac/aw/$f")"; curl -sfL --retry 3 "'"$B"'/annotated_waveforms/$f" -o "'"$C"'/vtac/aw/$f"; }'

# 3) PhysioNet/CinC Challenge 2021 training data: PTB-XL in full (trains the ECG encoder) plus up to
#    4,000 records per other source, drawn with numpy seed 0 exactly as in the paper. The other sources
#    fix the encoder's 17 output classes (codes common to PTB-XL and at least three other sources).
B=https://physionet.org/files/challenge-2021/1.0.3
mkdir -p "$C/cinc21"; cd "$C/cinc21"
curl -sfL "$B/SHA256SUMS.txt" -o SHA256SUMS.txt
python3 - <<'EOF'
import numpy as np
L=[l.split()[1] for l in open("SHA256SUMS.txt") if l.split()[1].startswith("training/") and l.split()[1].endswith(".hea")]
out=[]
for src in ["ptb-xl","cpsc_2018","cpsc_2018_extra","georgia","chapman_shaoxing","ningbo"]:
    r=sorted(x[:-4] for x in L if x.split("/")[1]==src)
    if src!="ptb-xl" and len(r)>4000: r=sorted(np.random.default_rng(0).choice(r,4000,replace=False))
    out+=[x+".hea" for x in r]+[x+".mat" for x in r]
open("want.txt","w").write("\n".join(out)+"\n")
EOF
export B
xargs -P 32 -n 1 sh -c 'f="$0"; [ -s "$f" ] && exit 0; mkdir -p "$(dirname "$f")"; curl -sfL --retry 3 "$B/$f" -o "$f" || echo FAIL "$f"' < want.txt
echo "Data in $C"

#!/bin/bash
# Download and unpack the public datasets of the post into $VFM_LAB/datasets.
# All are for research use, and some for non-commercial use only: read each dataset's terms (THIRD_PARTY.md).
# About 25 GB of archives, and as much again unpacked. Finished archives can be deleted.
#
#   bash scripts/fetch_datasets.sh                  # everything
#   bash scripts/fetch_datasets.sh davis hpatches   # some of them
set -euo pipefail
D="${VFM_LAB:-$(dirname "$0")/../lab}/datasets"
get() { mkdir -p "$(dirname "$1")"; curl -L --fail --retry 20 --retry-delay 10 --retry-all-errors -C - -sS -o "$1" "$2"; echo "ok $1"; }
check() { echo "$3  $2" | "$1" -c --status - || { echo "wrong checksum: $2" >&2; exit 1; }; }
want="${*:-ade nyu spair coco davis tapvid pascal voc hpatches mvtec visa}"
for name in $want; do
  case $name in
    ade)      # ADE20K scene parsing: probes, scene, decoders
      get "$D/ade20k/ADEChallengeData2016.zip" http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
      unzip -q -n "$D/ade20k/ADEChallengeData2016.zip" -d "$D/ade20k" ;;
    nyu)      # NYU Depth v2, labeled part: depth, surface normals
      get "$D/nyuv2/splits.mat" http://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat
      get "$D/nyuv2/nyu_depth_v2_labeled.mat" http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat ;;
    spair)    # SPair-71k: semantic correspondence
      get "$D/spair/SPair-71k.tar.gz" http://cvlab.postech.ac.kr/research/SPair-71k/data/SPair-71k.tar.gz
      tar -xzf "$D/spair/SPair-71k.tar.gz" -C "$D/spair" ;;
    coco)     # COCO val2017 with its panoptic annotations: instance separation, edges
      get "$D/coco/panoptic_annotations_trainval2017.zip" http://images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip
      get "$D/coco/val2017.zip" http://images.cocodataset.org/zips/val2017.zip
      unzip -q -n "$D/coco/val2017.zip" -d "$D/coco"
      unzip -q -n -j "$D/coco/panoptic_annotations_trainval2017.zip" annotations/panoptic_val2017.json annotations/panoptic_val2017.zip -d "$D/coco/annotations"
      unzip -q -n "$D/coco/annotations/panoptic_val2017.zip" -d "$D/coco/annotations" ;;
    davis)    # DAVIS 2017 trainval, 480p: video object segmentation
      get "$D/davis/DAVIS-2017-trainval-480p.zip" https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
      unzip -q -n "$D/davis/DAVIS-2017-trainval-480p.zip" -d "$D/davis" ;;
    tapvid)   # TAP-Vid DAVIS: point tracking
      get "$D/tapvid/tapvid_davis.zip" https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip
      unzip -q -n "$D/tapvid/tapvid_davis.zip" -d "$D/tapvid" ;;
    pascal)   # Pascal-Part annotations: part segmentation (with the images of voc)
      get "$D/pascal-part/trainval.tar.gz" http://roozbehm.info/pascal-parts/trainval.tar.gz
      tar -xzf "$D/pascal-part/trainval.tar.gz" -C "$D/pascal-part" ;;
    voc)      # the images and the split of PASCAL VOC 2010
      get "$D/voc2010/VOCtrainval_03-May-2010.tar" http://host.robots.ox.ac.uk/pascal/VOC/voc2010/VOCtrainval_03-May-2010.tar
      check md5sum "$D/voc2010/VOCtrainval_03-May-2010.tar" da459979d0c395079b5c75ee67908abb
      tar -xf "$D/voc2010/VOCtrainval_03-May-2010.tar" -C "$D/voc2010" VOCdevkit/VOC2010/JPEGImages VOCdevkit/VOC2010/ImageSets/Main ;;
    hpatches) # HPatches sequences: geometric correspondence. The first author's copy on the Hugging Face Hub.
      get "$D/hpatches/hpatches-sequences-release.zip" https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip
      unzip -q -n "$D/hpatches/hpatches-sequences-release.zip" -d "$D/hpatches" ;;
    mvtec)    # MVTec AD: anomaly detection. MVTec's own link had stopped working, so this is a copy on the Hub, checked
              # against the SHA-256 that the anomalib library has for the official file.
      get "$D/mvtec/mvtec_anomaly_detection.tar.xz" https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/resolve/main/mvtec_anomaly_detection.tar.xz
      check sha256sum "$D/mvtec/mvtec_anomaly_detection.tar.xz" cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d
      tar -xJf "$D/mvtec/mvtec_anomaly_detection.tar.xz" -C "$D/mvtec" --no-same-permissions --delay-directory-restore
      chmod -R u+rwX "$D/mvtec"   # its folders are read-only
      touch "$D/mvtec/.complete" ;;
    visa)     # VisA: anomaly detection
      get "$D/visa/VisA_20220922.tar" https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
      check sha256sum "$D/visa/VisA_20220922.tar" 2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362
      tar -xf "$D/visa/VisA_20220922.tar" -C "$D/visa"
      touch "$D/visa/.complete" ;;
    *) echo "unknown dataset: $name (ade, nyu, spair, coco, davis, tapvid, pascal, voc, hpatches, mvtec, visa)" >&2; exit 1 ;;
  esac
done

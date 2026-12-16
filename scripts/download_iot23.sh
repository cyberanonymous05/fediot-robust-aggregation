#!/bin/bash
# IoT-23 (CC-BY, Stratosphere Lab / CTU Prague): labelled Zeek flow logs for a ~4 GB subset.
# Skipped for size: captures 7-1, 17-1, 33-1, 36-1, 39-1, 52-1 (1.5-10 GB each).
B=https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios
cd "$(dirname "$0")/../data/raw/iot23" || exit 1
for s in CTU-Honeypot-Capture-4-1 CTU-Honeypot-Capture-5-1 CTU-Honeypot-Capture-7-1 \
         CTU-IoT-Malware-Capture-1-1 CTU-IoT-Malware-Capture-3-1 CTU-IoT-Malware-Capture-8-1 \
         CTU-IoT-Malware-Capture-9-1 CTU-IoT-Malware-Capture-20-1 CTU-IoT-Malware-Capture-21-1 \
         CTU-IoT-Malware-Capture-34-1 CTU-IoT-Malware-Capture-35-1 CTU-IoT-Malware-Capture-42-1 \
         CTU-IoT-Malware-Capture-43-1 CTU-IoT-Malware-Capture-44-1 CTU-IoT-Malware-Capture-48-1 \
         CTU-IoT-Malware-Capture-49-1 CTU-IoT-Malware-Capture-60-1; do
  for try in 1 2 3; do
    curl -sL -C - -m 3000 -o "$s.conn.log.labeled" "$B/$s/bro/conn.log.labeled" && break
  done
  echo "done $s $(stat -f%z "$s.conn.log.labeled")"
done
echo ALL_DONE

"""NR SRS type 1 low-PAPR short sequences, without group or sequence hopping.

Source: 3GPP TS 38.211 v18.5.0, clauses 5.2.2, 6.4.1.4.2, tables
5.2.2.2-2 and 5.2.2.2-4. The table index is the sequence group u.
https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/18.05.00_60/ts_138211v180500p.pdf
"""

from __future__ import annotations

import numpy as np

# Encode the four permitted phases in ascending order. Digit d denotes
# phi = 2*d - 3, in pi/4 units. Within each group n increases left to right.
_PHASE_DIGITS = {
    12: (
        "020003012220",
        "032023112333",
        "033203123030",
        "001333030210",
        "011232212102",
        "003200013123",
        "213111012220",
        "103100012120",
        "013201032332",
        "011001032310",
        "030330113320",
        "010110331120",
        "013001021033",
        "021133011010",
        "230233321213",
        "023110011320",
        "111120133102",
        "122123311020",
        "023311033030",
        "003013331020",
        "323230123210",
        "032302222303",
        "033310010230",
        "310301333010",
        "012023331033",
        "032133021212",
        "123021211021",
        "003330120320",
        "213221112302",
        "030300311230",
    ),
    24: (
        "103132312010123010333000",
        "103220200201130333023300",
        "100211023101102232011300",
        "203101332122301000130100",
        "130013112323110232102100",
        "012002203110232101020000",
        "032312020210100001112200",
        "023121303101031110110330",
        "020311103210123121200000",
        "221012202120300310230200",
        "000130323201102232103230",
        "031321113322233200120230",
        "303102321101303113300300",
        "031313322023030012301100",
        "020113230213310301100030",
        "011020011312132013221100",
        "002133012112211302021110",
        "313120220030111110012200",
        "020200202000002002202200",
        "003321112012130101120310",
        "001110210130203033211200",
        "312130223103203111120000",
        "020302032101000023123330",
        "012011222331212110003210",
        "031011131130130301322100",
        "021001201022122333121210",
        "131133111310232200010100",
        "300133013222313013132100",
        "020202232001231032100000",
        "301231101310103132203000",
    ),
}
_PHASES = np.exp(0.25j * np.pi * np.array([-3, -1, 1, 3]))


def short_base(length: int, group: int) -> np.ndarray:
    if length not in _PHASE_DIGITS or not 0 <= group < 30:
        raise ValueError("nr_short requires 12 or 24 tones and group 0..29")
    indices = np.fromiter(map(int, _PHASE_DIGITS[length][group]), dtype=np.intp)
    return _PHASES[indices]


def short_period(comb: int) -> int:
    if comb not in (2, 4):
        raise ValueError("nr_short requires comb 2 or 4")
    return 8 if comb == 2 else 12


def short_shifts(comb: int, ports: int, indices: tuple[int, ...] | None) -> np.ndarray:
    period = short_period(comb)
    if ports not in (1, 2):
        raise ValueError("nr_short requires one or two fixed ports")
    expected = np.arange(ports, dtype=np.int32) * (period // ports)
    if indices is None:
        return expected
    if len(indices) != ports or any(not 0 <= i < period for i in indices):
        raise ValueError(f"nr_short requires one cyclic shift in [0, {period - 1}] per port")
    expected = (expected + indices[0]) % period
    if not np.array_equal(indices, expected):
        raise ValueError("nr_short dual-port cyclic shifts must differ by half a period")
    return expected

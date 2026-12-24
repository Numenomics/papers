#!/usr/bin/env python3
"""
Aegis-ABI Experiment 1: Unified 5-Task Gauntlet on NVIDIA T4 GPU
================================================================
Self-contained JAX / Optax / BlackJAX benchmark runnable via:
    colab run --gpu T4 --timeout 0 bench_gpu_exp1.py

Uses the exact shared `aegis_abi` package (`diagnostics.py`, `calibrator.py`,
`hodge.py`), imported directly when run locally or unpacked byte-for-byte on an
isolated remote Colab VM (verified by pytest).

Runs all 5 tasks head-to-head against a custom JAX OT-CFM baseline (following
the BayesFlow 2.x architecture) and BlackJAX NUTS:
  - Task 1: In-Distribution Amortized Inference (40 datasets, 4D nonlinear logistic)
  - Task 2: 12-Prior Zero-Retrain Sensitivity + Kallioinen Sweep + PSIS-LOO
            (Setting 2A: Tractable 4D Nonlinear Logistic; Setting 2B: Intractable 3D Latent, 5 datasets)
  - Task 3: Adversarial Local y_obs Stress Test (Global SBC Illusion on 50 stratified y_obs,
            exact discrete flow Jacobian, Tempered SMC-HMC Tier-2 escalation, NUTS evaluated)
  - Task 4: Self-Healing Misspecification Gauntlet (5 regimes x 50 = 250 datasets,
            exact exchangeable order-statistic Bonferroni gates, ellipsoid posterior content)
  - Task 5: Cycle-Consistent Pairwise Model Comparison (K=5 + M6 + Shift + Edge Fault + Kernel,
            stratified validation splits, unclipped M4 density, 4x reference budget check)

Emits complete structured JSON between ===AEGIS_EXP1_JSON_START=== and ===AEGIS_EXP1_JSON_END===.
"""

from __future__ import annotations

import base64
import json
import math
import subprocess
import sys
import time
import types
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple


def _ensure_packages() -> None:
    missing = []
    for pkg in ("blackjax", "optax", "scipy"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[setup] Installing {', '.join(missing)}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


_ensure_packages()

# Embedded verbatim fallback for isolated remote `colab run` execution
# (Verified byte-for-byte against aegis_abi/{diagnostics,calibrator,hodge}.py in test_aegis_abi.py)
_EMBEDDED_AEGIS_ABI: Dict[str, str] = {"calibrator.py": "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", "diagnostics.py": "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", "hodge.py": "eNrVPGtz20iO3/Ur+jxfSIfS2JnZrVvvODWJk3mUk8nUJHf5oFUYmmpJbVOkwib9GMf/fQH0m6RkJ3ubu3PVTCiyGw2gATSARvfe3t5zIfOaN5z9Us2XnM15Xq03lRSNqMqE5Td5wcerqqjKan3DsnYumoRl5ZyJOS8bsRDZWcEZh67jRdYWDSuqPCvEnxn2Hy2qmj3lSyHHT5/9yl5mN7xm37PohKCeVKUUsgEw7PdM1FdCcvaqmvOCnQAKWS1kVcaT0d7e3mi0qKs1S9NF27Q1T1MmAMe6AUTKqqGhpG7T3GxEuTTfn5Y3CXsucsD5JQyVsNcbbJwVCXvbbgo+GumGZbveAHmSlZvRaJQXmZQWqZ/rbLMi7hyNGPwBQv8NJM6zhs9ZXpUlz/FpY2goquX4GZAqgSN5AxxYIgB2JZoVm4fcrja8zqCJnIwItIErWd7KBsihrpJVJQ4km7rNEX8WXfK64dfsrGrLuUxYWTHJi8W4qKqN+jkH8kQOoAguzg+818iKS9HcqFmsND/Y4zHNod+CfcvOaoFo8uu8aKWg6SB4b4DHMIPYhfWnnQnJ2lJ8bHlxE8qJWKhRS/ywYBzIuGGbujonFhJoJXHrrKnFNSBctOuSnTCeniPUsir/5HXFIqBQ4SZj9vS350hxc1UhextR5o3uKFXPhADj4wXLao4fC1HyrJ6wX0uYt7oReVtkNTJoDVIB06P5fpq+oh7D1IB0E+RX7Mkx+z5hVytec5ChjAHyGXIIAHzHVvCqzsqL8aEizhAMknGipMIiZPAmsDeCF3MU5kaAeAUMlnlVg5BEh99+lzDzvxgRAv7eMNmdnokRXDV9c74AZRKlaNI0ojf4hxKU2F8X6Rp1UR4xAQp6zP7iPpE0HVldmqJqTUmfptA2wQ6z2Qz6/FaV3HXLiqK6SvW0HYHsVgW0+SkrpG4Us/ET6nNk+4CQGETYD+yx+4B/dYbqBjrT8hd1XdXRYs82XoP+sDOOM/M4YcuqYbfm291eHNA8uQA0AOfINIhH/vhELQpfiJntrbkxyAQAPA164F8kEnauJktAM5SNJY8UJur1uXst2CN2mGg84wDWrI+LkKkV4WP2tm65mzRgc4g90FbwMuJKi46P2cFRD9cei/dOlGEi2SqAZpaTEUZe8/WmuZnsxR28eAm4SN5E4QfQhKzk8x2cCwlExtTZVcqROYrpPXQ1SdQsZv9x3JWYHZLzAgkyUpOBPWwQIy06BPCuQxn+tQm71NJDbaYHszjxfh7O4iEkWxDmAwYEtSigWgjh56V5f+nefx4F0W17l7Dby7uYVW3DqoWSI+Keke/jWwV5iCBCDmTh8sHDvjELjz822epGqTyfTwYG4ikIToWiEa1FGSEjgXPr7Fo9DmJm+oAAoFg9GMXnZjFUYnur4dw9AE0cZ5LN55Hu02+h5XiSbTa83NLOGQqgV3e4T3tRkF0/UlAtKPtMWws2Zocx+/Zb9ng06g2VNlUq5tcA6ZaDEYcnsjjz64QpFQKfB70P7o9yF8IpU4N0Bxs33jfgDCyBHACZ4+qYc/AbrJsD6+hcoIenF/RnLPr04hO7ZqfxEYueMRmnt+L8Dg1EKoAcmZ5byM/gbbmZ4IIvo8jHx9rDhM3B4ePH0GxRVFnz1+8d3y212t5uIzmUomdT6iPQAB1ODoa+neO3sf+RoCG6z3y+kN8ITu+myHJwB9hLbPD+LdCFPlDgaV0qv49cO3QVopc036c0wRYkAZi8ZT/COFaNxBI6S8UqcCKyYjnR71YAJVjI1GuwSewHII6PDw/uWU/3FAmgJTihxtP9u3N1yZ5o/9bYTttu0l1nEf+XnVcpuOuXAfb4AjH3OPm6blbVkvxU6zvBkvvHe5QlsL7r6FkM6+QFryNgcGfU31MUQmQdMM4f9EdkZtj2RGHCb3hH3npihrLqoIdQ0hPQ4yItq3qdyo8KpGzXCuTJ/j44JNm1kMcHAZHPlK89B7UhJ/9IGSuO7M+MJy4WC3aS3h6BDt/Rkh2OrFqlvkuCq2nPDfGsQccD0RTHKDADxKAGWPF5POq7IsaQgTdOkFIXIHlGxMczDumAcSNrk1Pr5KPK0PvtA3Q0WY+BsorqMXUqr4jw6O/hNNutF701YKE1BXBpMgFxhwmc5sjXmN36yNyp+FktPWHcBUrD9nrQ937HcDRgyDH6dqypWAUhFLzik7Bbx0B3ozUXxogC7U++4rnnaHzD/uAfW4EhxlBciAGXNQGw1o178YuV0UkoGLahmrplXbUbI6hWWju+36WQQolP6EMaqdS2T36smwj+BQ9CrI2yhcKbsIPJQdxZIbbIf89VpoYGl6p2w0+FU4i+R4ISIUrPD8e/Zb1BGkUoZho4eRsi7vm+W4KCYYQ10udbkT7fhfRWxNUHmUqxBgKyMxmRPUS+z6tGG7jpEa6fGj36dT6LY/BTWLRlJI+T+wGOvfaDbqHB6Akt2bhm8vHfhqkCzhtH7TwebOHPwvmAFzcowgYmgI9HPVuownHVPkggHO8yl2gkQOdDnqEFXZLFPCShWFrzNYjXaNAevDBuEMK3uQoJayuX6KsByGalcyBB0J+CBmo99H3BgF4LbjCw2xYXk4+WsIu+2PdD5IdqxkDLC9fyfHtLXIKcz2jophWIcOy/Ft3X21bGMnXs9tZD+zKYp7cmi5S3dWFzhew5+NBv0YcG7we96OesJi/6At3oWvnTj/AB34zpzYXz658PedV2/I5Ruc+/blLnYVsWhE62Iy3UyOdT3bkbsEwV72dDHviOTjT+53YStlPfn0dGPXf5Mn6d5U1aVMv0bCGJtAQzvemfR8jOcp7VdXZDGSz301G8t7f3KttgB4iE6iV6uqwQF7wQq6qaSxb9lkBIhAs6jePiJkom/6Qa4HxPMIlnHRPetHWJA2aSBowIoyF3Vbu+6PFaklYV+STKo96WB6zTVdb4NLpPVxBRrBo/E+hahek/4ouyBB4gNvw8C9j2u0Kvk17/iXHZiDWlyg1rGKxYlQoGJk6N/qtUaGKGXoHCKGstSrEWf0LvpmpgLl60OURgEJcz+bHNamjM0dNjnz7VKnwAPdr/9Cl9/P6xc2nQLcP87FxkOjihfZNLzj5o1nzwBrKtLD7BUBZq1KyEVE5/v0vBM9mMVUfpEZSQM7lowZ7nVV3zAjcnxoqGn1++8RnyBwlNJ3km1SxrMUTjMIaIZZyDCHJEseawMOWioET0cswvVagvQz+ZWHXkJgTt1nhRc+5y/Fagj9WYnShMgcF+PhjaEpCbLOeAiBTzNivI1GH/sR7WlxknvMrYGe2gHrtsGlj+GsQQvRuwI53oGIeckkyzo1mQItazvSVJTGgeQ2BvlTAOI1GP/n6W9iokQQ+1iwiD1DZC8O+dgooCFl31HaGXV1vicmNEgIB3jpx+1szRvM+uLNOcGYIHPUZn8vsM8OG5haueyFW2wXzrg5JB/qJVOifAQYmH/cWAT9NyNuwz/qvssiTCCJgjuTIJCh8AjQ/srBENz0+oTX7D6JM19KFCofj2tUUvIVJphvqY6B5upSANTM02sF79eivDrtXv6ZmE0BBczs6OstXnXyLofwwG90QBhp9obydfSZ0HeKU5eeJz0i64epYxUIlUH53UOYwd28gOw3pwL+cgVMY4mAhQHswuXr7JM2AhDo07grgJHfL0lxQG7rATeYkRGC5o5ucjHDX+2hxembCnI1S1g4qkBcqk2Ow43JmPFVJGnRRJbgaM95kaOZNfJLxemMQ0wgI36e91u7+6+CqGWOF97vt74J7Aai6qWqZYK5HKbT6f3O7zoYNJWV/wGwVlYR/m/G3h7ElVYinDVv/Cc4zzCrfXcSuBks7gUZyp9BXMhOfePJXguEBH/hGtimmLqLKzG2QDJcDaEiISyT50yfnAotOEtq9ku9kUgs8ng46FDKdSPmAqu0OZDOCAx4AaArLU8ev9zgNj9YVBrsRCZ85AIFVuLJJGiyD04XwD0qWSiQ5Xfr3R5MFTpIH0dI5afWtS2/hrK2ArgLqGgQcZEZqQjiT21fNhYUQYOhyiz1hLHjiQEDPkK2DKQhSgDOQQyJ3VLJ5svRG4vXVC4nGzXnOwCTnmUtebisqYopP3bxnuIZzESTCjb1Ku7PEP2hwnNkP65D3aZbDT+rcKMtB30k3jlA82CWKcTnkKxjUrTcyN2kfQSZ2yghiKZL+AuKTpVORYiB/uy119QCZQEjrik+UkoVIZKmZR1TCx05uf0OeqynGQ+tIFNpFs8xXWXZ2m34ED18JkfdguJemcNxkaiQ8WOEZ8pdxghIhlMt9m6zOxbKtWKqpzIE5VVE2+doDwMI9CV/IQFlQ/FPVTjp0tGDMCe6Lyt6GoaW9kf/9xrNRzR0LcgkoUpI7UHkwOklE/87qBgJAmRfOuXpJdIUK2LtG2U6JJfohVsPN9r3lIcPbTpio8J4qP/+asBhYBTmUDPsTTsmMmnutBAjsQlFs16FiDiaskKhZqF+qM2vbsbKUEC36PaOP67DCESuctCGBt6stIn9Vb7Tju4ij/E7Sk4BDxgPHKaiwZZFooFFqeMhV2FJIZzVSIOryXDqWEPFXLezc0qmK6zuQFlXc4EsaaDzFuPkCPsIOpNZhaXbBwpmIWQ5Q2gT5CNlG/eorAumjOqZ8zCFpaUc+nmHlteIwqpBKZykBaLGbGCGCVWk+YbwM12bPTvHfkTXnYRiEIDTTnwq9uYGjhfnRaWVKgkX3utCGhDCw1jnmPMXcw7rzgpTprZZOqJOG8rjapkVqF3b9lyX4O49A6ZccKFrENrNhgzTOTeK/5WGeWsET2Z/aPf7Bbvv/VvW5Pz9OHqHjcTaEqFAHsUGbjIcl4DWdKEt5NbSQOQfTMD/xMdxj3W+zD1DBYTT3Asf433plAcEIkQY3XWQm+a0313CBDvErPimzNvyDhfJnpjw+LOXbY/Hcmodot0nn18gVJlkrDv1Hoj19p9NnL1y9eM0Kf/TnWRsfzD6viEiyYyVa9TN+9f0QlP+90spIcJHitK4He6Vog/E0ppkNYsjWRngP1FvQB3piiaJsVBg/sl5TjMoxVkftYT2WHjP0Pf6R8sYh4B6Qi8SXPLvn4dcnHWD84ft02TDYtGQfUPkUrUQrjBcrQgGOqPh+zTxRfp/wTEEA78ZoKhdchGH7ENPYweLfipaEVV2sWtTZTDxJruqAzrf7pucjAOS9pbpCJ4QtIe4vBo7JxoIfg3IKjiHbFxgSdOEB56P9rTiJ0MbwYTCJfehbinsqkHbnky3B192jSgw+AI9fwP3vZ5UtlXrDGNkQofkAR8WLPEEtFYyuQQKbARbc+sLsk1gW4ejisWHU2L+UqV4ZK44rkUsyYu8TpPrYbyEB3K+gSeuB5r5RuFQHIuOMjUfUcwEZ3zJZA4A8NLY6Vb+QmuLxM4Vvg6ZvavScINNGUePNjMdPOOZWv+ISarHNkUN+34wQU688mFxRk6FWKfpBF+GRGCdLJ9yac0RgM55s/puoMhC2K84dGW0F9MXrp5FOpAPPlxixQzzzcXGoxRdtozZ4eAXvt6179+ASGTteibIGYUDtUKYkCaabA9iJTk94TvHmgu0HbQei2oSaeSUW7DtuUFfVZMwTuX4nYfBq2xm0dV5emHD1KshbhNzXT8FF7E52vSBt+xH8737RQwFf91PmuJgE+69kIv/p0QJuArM9y1PvOr1mQHuD//hv8ly/bMLcu9Apw53K3E3OPV/21HWmtvqSru1xHcOk0L4+NuzQo7Ahv6k27G+kMqFUrRVcRP2uNHV67ezuafdv+RWvvlrihEQWPFEFeRicIJA7j/6uxgjfgaDSik2lNzbFUtlkp/qsZopfZ/PxIufVUS7a9wAxjpzo/Um/msqGnEWnV4HEje7LzJwEKgNqjjvwxKfBABkNsMEOQMXAfy5JO5WFdA505hZHQvYRhMJMZ6fAaC47EsnT7a7LJ8ostVXHDR+ioTi4C8AkbHyZsavIaVyuYcQ1v5B1FAs+WY2/C9lg1mGyqTRQoJZ3vQZ6EGqnzdNA1KPG6BMdIU7OknXMzEdN21iuSvUR/UGExsIlP6OhKyQjgthrTR0CkGyOeaVnVGE1nWi7OWlHMU+W+p49toWRKKQ8lJHkFRluFSX0LzK+bOkvzVVXPZVpjZs8lCw8mf9UHHHkp8Yixnx6xZxUxv5aMPNs8OG2JK7xPvNLm/uxaoTsxZ3uVfGF48jo6jXvF4Xo7K7fHo3UOMvolqwus2C7ZN4eHB6ba53DCTutWXkCo+OrNWxbRcRKmi+51YRJKcuc4Bx6ipVyhx80p1uTNVHj0eEKVT+zpEUTPnM9vwHfHM9RFdTXGLkyxGLpf8hrhq2O+pC9mKwJLddW2jIL5nYb57Ii9wGnqAWs3tAfIRRH15xGco1OVEsQhCxAxHJbA67z/9xr+CYvwJEx/jmnhO1VbF0fs6Rz3Ia9g9QyQOKt5doGg8ZBtzdeZQEswcnXMpgqe9pvcMV99jFkdRZBVf8NJbj9lrOeyV7Wlz3jQEcxqwejQGYa6pnRVDUYJB8F+YO5YFekvWDmRczrcSw8IAmVEH3Yt2Qd6cvssipmgMC3o1BrQg5HUO7R5iAXB6Bq/kR9Ln6AwhU6EJ2LbltlTSgFAG7tIjbS18d5SHHpKW8XA71Mg+DvHqoH40xvXHlxSVXWKZSQJ3+ng0xvHBqC4sZT2j/4S5t1KZ4VwJ2N96gXKw0XMp51Q2g1pjagKPQ8mf8HIidBUigoA1K9zLMXHYJSEIu6gPpGgt9EFvzkGr+psnjFYJxv0AhSN33QsCL1U1h2LlzERb2jxNnkXIFLRNS24ZCmFvxaolUvBmF7PcNquQyrdN7OSTO2r8DzAtWtx3auAuB6NPC2554gxqA45HQ+dys/0RfAI5voIOtNEr30Z0CHHgowEXlCB84QNPPlypMHH+hygEYsFzCo9nIcut0Cm1ueDXK3pXGN9Hjqo+pioOwwefg4kzpOjwKCgQyBmttm59RoeHW5rfj7zoermY795P4NlZsr2dFwzMujbt1BMHYF6DGoKyxT815ZBfSHtD3mAbPIdpXrkG8QdC7wnMBBy80avWfAaw+/H6pw4DLlrVdOYthIcHdtdHYTSOuotxy9oXeutt4VQNt0tuiwaONcVe74lmujyJuoyCBwldRTPaowLqGCxVFF3op5Fw9f6UfujWGOfqCDXP+DlhJ9O0wOifejmWAadDccmHkMeeOhKI9GLLow8quFDWW1LcmJUDQ3mhAhZLaop4qECg0VHlKbUZKYY1iXCAzp458Ig9ioDf6wc1siCoFNVGFw+IplSbMQ0Ibw4mBziuoCijFjGPUQUzCfe1PWRecC06q+Rm8M4CeMIGMv2Hc5vk2dl36SJuVjBdnNhjpt4OqPVvS6APm23aKE16/ZVHqP+SpbDEhpTmGKhk6WahadhfLmw/Y76xq8nJo9AMY06e54weqF80BsednVHD9UmfU2Gx8oYjUNgpXbNz8M0sSfHn6uBMAwWyPW52IP8lYXiC+ThS0TBBi0QaLWYqmm4t4E1fJJ3Qe4vhjHGS94d7HRdMwxxQzyXabPGtHv/Oix7Yc4xeN7Ew2OdMAvPKtMVPz3rQ3B3VSUMGKNAChWTbMLGj9faEiVCTbuq3jFbgi5Io6Wxc0yS5rutU6qu0DafjlzWm5iCZzpzWW9wRhX+g8cuQ1pBIGkBITb0jiQ+ZOX7vNVv5+ndJV5PMh+ezkFIW+aYpJ/wmQ1O9wNO7pb86oGMRpQfwmljNCzgH9xsDvPpPsMR8HS3EdnuM++A+SVOiUdp36oECH+R5RoS3eAmqd0aqY029dymwX56T1sM39lOzHpmbuJ7WiK2fL7jRr7fh64kydolpiqABArqM6xabniNtRNndZXNxzVfYE051sXREEzfq/cqPdB5lxNTQMr0xWJVnrebG2pIEcbBZHI6PtT3uNnGSkde/J0sUw82QSZA6Jnr90A8/P/UvxxG0oFQ8ubzEA92wS5FpmxYdEF5jzyr6xuTjspKgocTj9E6ptgFuvl8DL+ludwvZAEW3qvAo05vL5KDO1WyjGdWN9HNp1fpBaom/UwPqFiChnpa3uhLIErMGzauUN8eYqUacgZoN1lapy/oLpYzutSwyzAW6ZlCjrkInnzmum43MJeJBQStGEUkFOBIrMZuihu890rCOkLXwZxgo1jfEUPPiZoqKn4Zue0Qe4rGHkgypzOxVtYJMlah4LgWh3b56VN6+w5f3lHd9lWKhQFn79+yl+nPLML/PaKXv6an8fvb8eEd0P6E6Y1aWpfQhQNunKanCjlsjbEazD6VBEWnmBGKYxgdGOcfQ/2futLPT2d99r1+NFl6rzQ4xLTrWr+gF5aDQtRy7/V+YSd7xx8wU2Xqgu+9e/6ISGUZ7l//7LpnHszy51i1e+EbuGSwg8XkImyisdf2wFz3NdhGc8DEg8HbIartNV64CHTRGLrGQUO0Jbng67kz9AGisb5brn+X0EXcuf0AlMVC7OL2qD9uv/NnT55mPeVT1fSFiHzWFJLfEey84qElsF4l3nYQINC/9dHsLNs7HxztQ5WdyRAAPN+tWZsMiMO9YGYDlH3Dfq/pzl88nGltoSuI3EjeziuBx7SkukZwkaHaYfkcrE2gneqqX//EbI9bg9VZdkJ1nda7fgmS1+T/fb2WOn/x5VVbdIJPbSmlKDr24GSvDhslKzwcQWvlcG22K5LdVlByooUj016YvrtYnXkSyBB0Wazo2GYq02jQDEtJ8m4tCeK8q9Cizro9YJz7qk/yreUnOH6dD9Zh1tnWXohDnQ0d8QFB7VuEKW7c19msX1x1tVNJpAYXRQrw4BF6TzXsu3R3tR7C6vcePChObXvFeyvtcnnXbVEJX1jAZ88fWbp9a+Mcak+A7D0T4PGYyyc8duiQlSjA+6T0iYaL2VAbelDHHXkGtlaL1j2HZbaVu2FnqncjKN2vgA99hH97xXDIBSqGo8Ph3YI2YCTVs6EUd4vUqjM3bmep7h/hVU3jwSo2CD5AE6kCOjVeeUrOePdE+lnvKDQpVGAHXlC9eF5UEDOPF3ja2qq6PXpOh7AprWGnedD5D6zBGXgSHYNwNqDaE3DNcQ82GnuadJZiTwXBTTr99ktlfx7wvtxVlFcH5nOwnnp1e4V1ta5wGYlw2B+Vc/+jt/xIPABgXP4DVYJqL5PEGyqgXxzHPbGzSxKpFa5Ll3hHPV1XF4/+CeLzMu4="}


def _import_aegis_modules():
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    try:
        from aegis_abi import calibrator as cal_mod
        from aegis_abi import diagnostics as diag_mod
        from aegis_abi import hodge as hodge_mod
        return diag_mod, cal_mod, hodge_mod
    except ImportError:
        if not all(k in _EMBEDDED_AEGIS_ABI for k in ("diagnostics.py", "calibrator.py", "hodge.py")):
            raise
        pkg = types.ModuleType("aegis_abi")
        pkg.__path__ = []
        sys.modules["aegis_abi"] = pkg
        loaded = {}
        for mod_name in ("diagnostics", "calibrator", "hodge"):
            fname = f"{mod_name}.py"
            mod = types.ModuleType(f"aegis_abi.{mod_name}")
            sys.modules[f"aegis_abi.{mod_name}"] = mod
            src = zlib.decompress(base64.b64decode(_EMBEDDED_AEGIS_ABI[fname])).decode("utf-8")
            exec(compile(src, f"aegis_abi/{fname}", "exec"), mod.__dict__)
            loaded[mod_name] = mod
        return loaded["diagnostics"], loaded["calibrator"], loaded["hodge"]


_diag, _cal, _hodge = _import_aegis_modules()

psis_log_weights = _diag.psis_log_weights
joint_local_certificate = _diag.joint_local_certificate
snis_polish = _diag.snis_polish
prepare_tier2_hmc_init = _diag.prepare_tier2_hmc_init
run_tier2_hmc_or_refuse = _diag.run_tier2_hmc_or_refuse
route_simulator_only = _diag.route_simulator_only
psis_loo = _diag.psis_loo
global_sbc_audit = _diag.global_sbc_audit
summary_mmd_score = _diag.summary_mmd_score
summary_mmd_loo_on_ref = _diag.summary_mmd_loo_on_ref
roc_auc_and_recall = _diag.roc_auc_and_recall
marginal_w1 = _diag.marginal_w1
sliced_w1 = _diag.sliced_wasserstein_1
kallioinen_power_scaling = _diag.kallioinen_power_scaling

ar1_prewhitened_hac = _cal.ar1_prewhitened_hac_inflation
exchangeable_order_statistic_threshold = _cal.exchangeable_order_statistic_threshold
PairwiseGraphHodge = _hodge.PairwiseGraphHodge

import blackjax
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
import optax
from jax import lax, random, value_and_grad, vmap
from scipy.special import gammaln as sp_gammaln
from scipy.special import logsumexp as sp_logsumexp

jax.config.update("jax_default_matmul_precision", "highest")
print(f"[env] JAX {jax.__version__} | BlackJAX {blackjax.__version__} | Devices: {jax.devices()}", flush=True)

# Unified Layer-2 certificate thresholds across ALL experiments
K_THRESH = 0.5
ESS_FRAC_THRESH = 0.15
MIN_ESS_ABS = 150.0


def count_params(pytree: Any) -> int:
    return int(sum(int(x.size) for x in jax.tree_util.tree_leaves(pytree)))


def split_rhat(chains: np.ndarray) -> float:
    """Compute maximum split-Rhat across coordinates for chains of shape (C, S, D)."""
    c, s, d = chains.shape
    half = s // 2
    if half < 4:
        return float("nan")
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    m = split.shape[0]
    n = split.shape[1]
    chain_means = np.mean(split, axis=1)
    chain_vars = np.var(split, axis=1, ddof=1)
    B = n * np.var(chain_means, axis=0, ddof=1)
    W = np.mean(chain_vars, axis=0)
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    rhat = np.sqrt(np.maximum(var_hat / np.maximum(W, 1e-12), 1.0))
    return float(np.max(rhat))


def paired_bootstrap_auc_ci(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 1234,
) -> Dict[str, float]:
    """Stratified bootstrap 95% CI for ROC-AUC (and optional paired delta AUC_a - AUC_b)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(labels, dtype=np.int32)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = None if scores_b is None else np.asarray(scores_b, dtype=np.float64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    aucs_a = np.empty(n_boot, dtype=np.float64)
    deltas = np.empty(n_boot, dtype=np.float64) if sb is not None else None
    for b in range(n_boot):
        idx = np.r_[
            rng.choice(pos_idx, size=pos_idx.size, replace=True),
            rng.choice(neg_idx, size=neg_idx.size, replace=True),
        ]
        aucs_a[b] = roc_auc_and_recall(y[idx], sa[idx])["roc_auc"]
        if sb is not None and deltas is not None:
            deltas[b] = aucs_a[b] - roc_auc_and_recall(y[idx], sb[idx])["roc_auc"]
    out = {
        "ci_lo": float(np.quantile(aucs_a, 0.025)),
        "ci_hi": float(np.quantile(aucs_a, 0.975)),
        "se": float(np.std(aucs_a, ddof=1)),
    }
    if deltas is not None:
        out["delta_mean"] = float(np.mean(deltas))
        out["delta_ci_lo"] = float(np.quantile(deltas, 0.025))
        out["delta_ci_hi"] = float(np.quantile(deltas, 0.975))
        out["delta_p_gt_0"] = float(np.mean(deltas > 0.0))
    return out


# =============================================================================
# 1. Shared Neural Building Blocks (Pure JAX/Optax)
# =============================================================================


def init_mlp(key: jax.Array, dims: List[int], scale: float = 1.0) -> List[Tuple[jnp.ndarray, jnp.ndarray]]:
    params = []
    keys = random.split(key, len(dims) - 1)
    for k, (din, dout) in zip(keys, zip(dims[:-1], dims[1:])):
        w = random.normal(k, (din, dout)) * (scale / math.sqrt(din))
        b = jnp.zeros((dout,))
        params.append((w, b))
    return params


def apply_mlp(params: List[Tuple[jnp.ndarray, jnp.ndarray]], x: jnp.ndarray) -> jnp.ndarray:
    h = x
    for w, b in params[:-1]:
        h = jax.nn.silu(h @ w + b)
    w, b = params[-1]
    return h @ w + b


# --- Conditional RealNVP (Tractable-Density Heavy-Tailed Student-t Base) ---

def _realnvp_mask(dim: int, idx: int) -> jnp.ndarray:
    m = np.zeros(dim, dtype=np.float32)
    if idx % 2 == 0:
        m[: dim // 2] = 1.0
    else:
        m[dim // 2 :] = 1.0
    return jnp.asarray(m)


def init_realnvp(key: jax.Array, dim: int, cond_dim: int, n_layers: int = 6, hidden: int = 96) -> List[List[Tuple[jnp.ndarray, jnp.ndarray]]]:
    keys = random.split(key, n_layers)
    layers = []
    for idx in range(n_layers):
        net = init_mlp(keys[idx], [dim + cond_dim, hidden, hidden, 2 * dim], scale=0.6)
        w_last, b_last = net[-1]
        net[-1] = (jnp.zeros_like(w_last), jnp.zeros_like(b_last))
        layers.append(net)
    return layers


def student_t_base_logpdf(z: jnp.ndarray, df: float = 6.0) -> jnp.ndarray:
    c = jsp.gammaln(0.5 * (df + 1.0)) - jsp.gammaln(0.5 * df) - 0.5 * jnp.log(df * jnp.pi)
    return jnp.sum(c - 0.5 * (df + 1.0) * jnp.log1p((z * z) / df), axis=-1)


def realnvp_log_prob(params: List[Any], theta: jnp.ndarray, cond: jnp.ndarray, df: float = 6.0) -> jnp.ndarray:
    dim = theta.shape[-1]
    z = theta
    log_det = jnp.zeros(theta.shape[:-1])
    for idx in range(len(params) - 1, -1, -1):
        net = params[idx]
        m = _realnvp_mask(dim, idx)
        z_m = z * m
        st = apply_mlp(net, jnp.concatenate([z_m, cond], axis=-1))
        s, t = jnp.split(st, 2, axis=-1)
        s = 2.5 * jnp.tanh(s / 2.5) * (1.0 - m)
        t = t * (1.0 - m)
        z = z_m + (1.0 - m) * (z - t) * jnp.exp(-s)
        log_det = log_det - jnp.sum(s, axis=-1)
    return student_t_base_logpdf(z, df=df) + log_det


def realnvp_sample_and_log_prob(
    params: List[Any], key: jax.Array, cond: jnp.ndarray, n_samples: int, dim: int, df: float = 6.0
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    k1, k2 = random.split(key)
    g = random.normal(k1, (n_samples, dim))
    u = 2.0 * random.gamma(k2, 0.5 * df, shape=(n_samples, dim))
    z = g * jnp.sqrt(df / u)
    log_q = student_t_base_logpdf(z, df=df)
    cond_b = jnp.broadcast_to(cond[None, :], (n_samples, cond.shape[-1]))
    x = z
    for idx, net in enumerate(params):
        m = _realnvp_mask(dim, idx)
        x_m = x * m
        st = apply_mlp(net, jnp.concatenate([x_m, cond_b], axis=-1))
        s, t = jnp.split(st, 2, axis=-1)
        s = 2.5 * jnp.tanh(s / 2.5) * (1.0 - m)
        t = t * (1.0 - m)
        x = x_m + (1.0 - m) * (x * jnp.exp(s) + t)
        log_q = log_q - jnp.sum(s, axis=-1)
    return x, log_q


# --- Custom JAX OT-CFM Baseline (Following the BayesFlow 2.x Architecture) ---

def init_ot_cfm(key: jax.Array, dim: int, cond_dim: int, hidden: int = 128) -> List[Tuple[jnp.ndarray, jnp.ndarray]]:
    return init_mlp(key, [dim + cond_dim + 16, hidden, hidden, hidden, dim])


def time_embed(t: jnp.ndarray) -> jnp.ndarray:
    freqs = jnp.exp(jnp.linspace(0.0, math.log(100.0), 8))
    ang = t[..., None] * freqs
    return jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)


def cfm_velocity(params: Any, x: jnp.ndarray, t: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
    te = time_embed(t)
    return apply_mlp(params, jnp.concatenate([x, cond, te], axis=-1))


def cfm_sample_heun(params: Any, key: jax.Array, cond: jnp.ndarray, n_samples: int, dim: int, n_steps: int = 16) -> jnp.ndarray:
    x = random.normal(key, (n_samples, dim))
    cond_b = jnp.broadcast_to(cond[None, :], (n_samples, cond.shape[-1]))
    dt = 1.0 / n_steps

    def step_fn(i, cur_x):
        t0 = jnp.full((n_samples,), i * dt)
        t1 = jnp.full((n_samples,), (i + 1) * dt)
        v0 = cfm_velocity(params, cur_x, t0, cond_b)
        x_pred = cur_x + dt * v0
        v1 = cfm_velocity(params, x_pred, t1, cond_b)
        return cur_x + 0.5 * dt * (v0 + v1)

    return lax.fori_loop(0, n_steps, step_fn, x)


def cfm_sample_and_exact_discrete_log_prob(
    params: Any, key: jax.Array, cond: jnp.ndarray, n_samples: int, dim: int, n_steps: int = 24
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Discrete change-of-variables log-density along sampled Heun paths via per-step log|det J_step|.

    Unlike continuous-divergence approximation, this computes the exact Jacobian determinant
    of each discrete Heun update F_i(x) = x + 0.5*dt*(v(x, t_i) + v(x + dt*v(x, t_i), t_{i+1}))
    along every sampled particle trajectory, and returns min_sign across all steps/particles to
    check local orientation-preserving invertibility on sampled paths. Note: global bijectivity
    of unconstrained Heun maps (ruling out multi-preimage collisions) is not structurally enforced
    and would require a global contraction bound Lip(F_i - I) < 1.
    """
    z0 = random.normal(key, (n_samples, dim))
    log_p0 = jnp.sum(-0.5 * math.log(2.0 * math.pi) - 0.5 * z0**2, axis=-1)
    dt = 1.0 / n_steps

    def heun_one_step(x_one: jnp.ndarray, t0: jnp.ndarray, t1: jnp.ndarray) -> jnp.ndarray:
        v0 = cfm_velocity(params, x_one, t0, cond)
        x_pred = x_one + dt * v0
        v1 = cfm_velocity(params, x_pred, t1, cond)
        return x_one + 0.5 * dt * (v0 + v1)

    def step_and_logdet(x_one: jnp.ndarray, t0: jnp.ndarray, t1: jnp.ndarray):
        nxt = heun_one_step(x_one, t0, t1)
        jac = jax.jacfwd(lambda z: heun_one_step(z, t0, t1))(x_one)
        sign, logabsdet = jnp.linalg.slogdet(jac)
        return nxt, logabsdet, sign

    step_batch = vmap(step_and_logdet, in_axes=(0, None, None))

    def loop_fn(i, state):
        cur_x, cur_logp, cur_min_sign = state
        t0 = jnp.asarray(i * dt, dtype=jnp.float32)
        t1 = jnp.asarray((i + 1) * dt, dtype=jnp.float32)
        nxt_x, lad, sgn = step_batch(cur_x, t0, t1)
        return nxt_x, cur_logp - lad, jnp.minimum(cur_min_sign, jnp.min(sgn))

    return lax.fori_loop(0, n_steps, loop_fn, (z0, log_p0, jnp.asarray(1.0, dtype=jnp.float32)))


# --- Fast Batched BlackJAX Warm-Start HMC (with Diagnostics) ---

def run_warm_preconditioned_hmc_with_diag(
    log_prob_fn: Callable[[jnp.ndarray], jnp.ndarray],
    key: jax.Array,
    init_positions: jnp.ndarray,
    inv_mass_diag: jnp.ndarray,
    step_size: float = 0.20,
    n_chains: int = 8,
    n_burn: int = 40,
    n_samples: int = 160,
    n_leapfrog: int = 6,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Warmup-free preconditioned BlackJAX HMC returning (chains[C,S,D], accept_rate, n_div)."""
    hmc = blackjax.hmc(
        log_prob_fn,
        step_size=jnp.asarray(step_size, dtype=jnp.float32),
        inverse_mass_matrix=inv_mass_diag,
        num_integration_steps=n_leapfrog,
    )

    def run_chain(k, pos0):
        st = hmc.init(pos0)

        def step(s, kk):
            s, info = hmc.step(kk, s)
            return s, (s.position, info.is_accepted, info.is_divergent)

        _, (traj, acc, div) = lax.scan(step, st, random.split(k, n_burn + n_samples))
        return traj[n_burn:], jnp.mean(acc[n_burn:].astype(jnp.float32)), jnp.sum(div[n_burn:].astype(jnp.int32))

    chains, accs, divs = vmap(run_chain)(random.split(key, n_chains), init_positions)
    return chains, jnp.mean(accs), jnp.sum(divs)


def run_warm_preconditioned_hmc(
    log_prob_fn: Callable[[jnp.ndarray], jnp.ndarray],
    key: jax.Array,
    init_positions: jnp.ndarray,
    inv_mass_diag: jnp.ndarray,
    step_size: float = 0.20,
    n_chains: int = 8,
    n_burn: int = 40,
    n_samples: int = 160,
    n_leapfrog: int = 6,
) -> jnp.ndarray:
    chains, _, _ = run_warm_preconditioned_hmc_with_diag(
        log_prob_fn, key, init_positions, inv_mass_diag, step_size, n_chains, n_burn, n_samples, n_leapfrog
    )
    return chains.reshape(-1, init_positions.shape[-1])


# =============================================================================
# 2. TASKS 1 & 2: 4D Nonlinear Logistic (Tractable) + 3D Latent (Intractable)
# =============================================================================


def build_12_priors() -> List[Dict[str, Any]]:
    return [
        {"name": "tight_normal", "family": "normal", "loc": 0.0, "scale": 0.5},
        {"name": "shifted_conflict", "family": "normal", "loc": -1.2, "scale": 0.6},
        {"name": "student_t2", "family": "student_t", "df": 2.0, "loc": 0.0, "scale": 1.0},
        {"name": "cauchy", "family": "cauchy", "loc": 0.0, "scale": 0.8},
        {"name": "skew_normal", "family": "skew_normal", "loc": 0.0, "scale": 1.0, "skew": 3.5},
        {"name": "truncated", "family": "truncated_normal", "loc": 0.2, "scale": 1.0, "low": -0.3},
        {"name": "bimodal", "family": "bimodal_mixture", "loc1": -0.8, "loc2": 1.0, "scale": 0.55},
        {"name": "laplace_sparse", "family": "laplace", "loc": 0.0, "scale": 0.7},
        {"name": "power_alpha_0p25", "family": "power_scaled", "loc": 0.0, "scale": 1.0, "alpha": 0.25},
        {"name": "power_alpha_0p50", "family": "power_scaled", "loc": 0.0, "scale": 1.0, "alpha": 0.50},
        {"name": "power_alpha_2p00", "family": "power_scaled", "loc": 0.0, "scale": 1.0, "alpha": 2.00},
        {"name": "power_alpha_4p00", "family": "power_scaled", "loc": 0.0, "scale": 1.0, "alpha": 4.00},
    ]


def prior_logpdf_jax(theta: jnp.ndarray, spec: Dict[str, Any]) -> jnp.ndarray:
    fam = spec["family"]
    if fam == "normal":
        mu, sd = spec["loc"], spec["scale"]
        return jnp.sum(-0.5 * math.log(2.0 * math.pi) - math.log(sd) - 0.5 * ((theta - mu) / sd) ** 2, axis=-1)
    if fam == "student_t":
        df, mu, sd = spec["df"], spec["loc"], spec["scale"]
        z = (theta - mu) / sd
        c = jsp.gammaln(0.5 * (df + 1.0)) - jsp.gammaln(0.5 * df) - 0.5 * jnp.log(df * jnp.pi) - jnp.log(sd)
        return jnp.sum(c - 0.5 * (df + 1.0) * jnp.log1p((z * z) / df), axis=-1)
    if fam == "cauchy":
        mu, sd = spec["loc"], spec["scale"]
        z = (theta - mu) / sd
        return jnp.sum(-jnp.log(jnp.pi * sd) - jnp.log1p(z * z), axis=-1)
    if fam == "skew_normal":
        mu, sd, sk = spec["loc"], spec["scale"], spec["skew"]
        z = (theta - mu) / sd
        lp = -0.5 * math.log(2.0 * math.pi) - 0.5 * z * z
        lcdf = jsp.log_ndtr(sk * z)
        return jnp.sum(math.log(2.0) - math.log(sd) + lp + lcdf, axis=-1)
    if fam == "truncated_normal":
        mu, sd, low = spec["loc"], spec["scale"], spec["low"]
        in_supp = jnp.all(theta > low, axis=-1)
        lz = jsp.log_ndtr(-(low - mu) / sd)
        lp = jnp.sum(-0.5 * math.log(2.0 * math.pi) - math.log(sd) - 0.5 * ((theta - mu) / sd) ** 2 - lz, axis=-1)
        return jnp.where(in_supp, lp, -jnp.inf)
    if fam == "bimodal_mixture":
        m1, m2, sd = spec["loc1"], spec["loc2"], spec["scale"]
        lp1 = jnp.sum(-0.5 * math.log(2.0 * math.pi) - math.log(sd) - 0.5 * ((theta - m1) / sd) ** 2, axis=-1)
        lp2 = jnp.sum(-0.5 * math.log(2.0 * math.pi) - math.log(sd) - 0.5 * ((theta - m2) / sd) ** 2, axis=-1)
        return jsp.logsumexp(jnp.stack([lp1, lp2], axis=0), axis=0) - math.log(2.0)
    if fam == "laplace":
        mu, b = spec["loc"], spec["scale"]
        return jnp.sum(-math.log(2.0 * b) - jnp.abs(theta - mu) / b, axis=-1)
    if fam == "power_scaled":
        mu, sd, alpha = spec["loc"], spec["scale"], spec["alpha"]
        sd_eff = sd / math.sqrt(alpha)
        return jnp.sum(-0.5 * math.log(2.0 * math.pi) - math.log(sd_eff) - 0.5 * ((theta - mu) / sd_eff) ** 2, axis=-1)
    raise ValueError(fam)


def sample_prior_jax(key: jax.Array, spec: Dict[str, Any], n: int, d: int) -> jnp.ndarray:
    """Exact unclipped prior sampler with fixed truncated-normal sample counter (M7)."""
    fam = spec["family"]
    if fam == "normal":
        return spec["loc"] + spec["scale"] * random.normal(key, (n, d))
    if fam == "student_t":
        k1, k2 = random.split(key)
        df = spec["df"]
        g = random.normal(k1, (n, d))
        u = 2.0 * random.gamma(k2, 0.5 * df, shape=(n, d))
        return spec["loc"] + spec["scale"] * g * jnp.sqrt(df / u)
    if fam == "cauchy":
        # True unclipped Cauchy draw (no artificial training clipping!)
        return spec["loc"] + spec["scale"] * random.cauchy(key, (n, d))
    if fam == "skew_normal":
        k1, k2 = random.split(key)
        sk = spec["skew"]
        delta = sk / math.sqrt(1.0 + sk * sk)
        u0 = jnp.abs(random.normal(k1, (n, d)))
        u1 = random.normal(k2, (n, d))
        z = delta * u0 + math.sqrt(1.0 - delta * delta) * u1
        return spec["loc"] + spec["scale"] * z
    if fam == "truncated_normal":
        # Fixed rejection sampler counting ACCEPTED SAMPLES, seeded from BOTH 32-bit key words
        key_bits = np.asarray(random.bits(key, shape=(2,), dtype=jnp.uint32), dtype=np.uint64)
        seed_64 = int(key_bits[0]) | (int(key_bits[1]) << 32)
        rng = np.random.default_rng(seed_64)
        out = []
        n_acc = 0
        batch_sz = max(n * 2, 1024)
        while n_acc < n:
            cand = spec["loc"] + spec["scale"] * rng.normal(size=(batch_sz, d))
            ok = cand[np.all(cand > spec["low"], axis=1)]
            if ok.shape[0] > 0:
                out.append(ok)
                n_acc += int(ok.shape[0])
        return jnp.asarray(np.vstack(out)[:n], dtype=jnp.float32)
    if fam == "bimodal_mixture":
        k1, k2 = random.split(key)
        comp = random.bernoulli(k1, 0.5, shape=(n, 1))
        mu = jnp.where(comp, spec["loc1"], spec["loc2"])
        return mu + spec["scale"] * random.normal(k2, (n, d))
    if fam == "laplace":
        return spec["loc"] + spec["scale"] * random.laplace(key, (n, d))
    if fam == "power_scaled":
        sd_eff = spec["scale"] / math.sqrt(spec["alpha"])
        return spec["loc"] + sd_eff * random.normal(key, (n, d))
    raise ValueError(fam)


FAM_TO_ID = {
    "normal": 0, "student_t": 1, "cauchy": 2, "skew_normal": 3,
    "truncated_normal": 4, "bimodal_mixture": 5, "laplace": 6, "power_scaled": 7,
}


def spec_to_params(spec: Dict[str, Any]) -> Tuple[int, float, float, float]:
    fid = FAM_TO_ID[spec["family"]]
    if fid in (0, 2, 6):
        return fid, float(spec["loc"]), float(spec["scale"]), 1.0
    if fid == 1:
        return fid, float(spec["loc"]), float(spec["scale"]), float(spec["df"])
    if fid == 3:
        return fid, float(spec["loc"]), float(spec["scale"]), float(spec["skew"])
    if fid == 4:
        return fid, float(spec["loc"]), float(spec["scale"]), float(spec["low"])
    if fid == 5:
        return fid, float(spec["loc1"]), float(spec["loc2"]), float(spec["scale"])
    if fid == 7:
        return fid, float(spec["loc"]), float(spec["scale"]), float(spec["alpha"])
    raise ValueError(spec)


def prior_logpdf_param_jax(theta: jnp.ndarray, fam_id: jnp.ndarray, p1: jnp.ndarray, p2: jnp.ndarray, p3: jnp.ndarray) -> jnp.ndarray:
    lp0 = jnp.sum(-0.5 * math.log(2.0 * math.pi) - jnp.log(jnp.maximum(p2, 1e-4)) - 0.5 * ((theta - p1) / jnp.maximum(p2, 1e-4)) ** 2, axis=-1)
    df1 = jnp.maximum(p3, 1.0)
    z1 = (theta - p1) / jnp.maximum(p2, 1e-4)
    c1 = jsp.gammaln(0.5 * (df1 + 1.0)) - jsp.gammaln(0.5 * df1) - 0.5 * jnp.log(df1 * jnp.pi) - jnp.log(jnp.maximum(p2, 1e-4))
    lp1 = jnp.sum(c1 - 0.5 * (df1 + 1.0) * jnp.log1p((z1 * z1) / df1), axis=-1)
    z2 = (theta - p1) / jnp.maximum(p2, 1e-4)
    lp2 = jnp.sum(-jnp.log(jnp.pi * jnp.maximum(p2, 1e-4)) - jnp.log1p(z2 * z2), axis=-1)
    z3 = (theta - p1) / jnp.maximum(p2, 1e-4)
    lp3 = jnp.sum(math.log(2.0) - jnp.log(jnp.maximum(p2, 1e-4)) - 0.5 * math.log(2.0 * math.pi) - 0.5 * z3 * z3 + jsp.log_ndtr(p3 * z3), axis=-1)
    in_supp = jnp.all(theta > p3, axis=-1)
    lz4 = jsp.log_ndtr(-(p3 - p1) / jnp.maximum(p2, 1e-4))
    lp4_raw = jnp.sum(-0.5 * math.log(2.0 * math.pi) - jnp.log(jnp.maximum(p2, 1e-4)) - 0.5 * ((theta - p1) / jnp.maximum(p2, 1e-4)) ** 2 - lz4, axis=-1)
    # Exact truncated-normal support matching prior_logpdf_jax (-inf outside support)
    lp4 = jnp.where(in_supp, lp4_raw, -jnp.inf)
    sd5 = jnp.maximum(p3, 1e-4)
    lp5a = jnp.sum(-0.5 * math.log(2.0 * math.pi) - jnp.log(sd5) - 0.5 * ((theta - p1) / sd5) ** 2, axis=-1)
    lp5b = jnp.sum(-0.5 * math.log(2.0 * math.pi) - jnp.log(sd5) - 0.5 * ((theta - p2) / sd5) ** 2, axis=-1)
    lp5 = jsp.logsumexp(jnp.stack([lp5a, lp5b], axis=0), axis=0) - math.log(2.0)
    b6 = jnp.maximum(p2, 1e-4)
    lp6 = jnp.sum(-jnp.log(2.0 * b6) - jnp.abs(theta - p1) / b6, axis=-1)
    sd7 = jnp.maximum(p2, 1e-4) / jnp.sqrt(jnp.maximum(p3, 1e-4))
    lp7 = jnp.sum(-0.5 * math.log(2.0 * math.pi) - jnp.log(sd7) - 0.5 * ((theta - p1) / sd7) ** 2, axis=-1)
    all_lps = jnp.stack([lp0, lp1, lp2, lp3, lp4, lp5, lp6, lp7], axis=0)
    return all_lps[fam_id]


def run_tasks_1_and_2() -> Dict[str, Any]:
    print("\n=== Running Tasks 1 & 2 (ID Inference + 12-Prior Sensitivity & PSIS-LOO) ===", flush=True)
    t_start_all = time.perf_counter()

    rng_x = np.random.default_rng(2026)
    N_LOG = 60
    D_LOG = 4
    X_np = rng_x.normal(0.0, 1.0, size=(N_LOG, 3)).astype(np.float32)
    X_j = jnp.asarray(X_np)
    Phi_j = jnp.stack([jnp.ones(N_LOG), X_j[:, 0], X_j[:, 1], X_j[:, 2], 0.35 * X_j[:, 0] * X_j[:, 1]], axis=1)

    def log_lik_logistic_pointwise(theta: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        eta = (
            theta[..., 0:1]
            + theta[..., 1:2] * X_j[:, 0]
            + theta[..., 2:3] * X_j[:, 1]
            + theta[..., 3:4] * X_j[:, 2]
            + 0.35 * (theta[..., 1:2] * theta[..., 2:3]) * (X_j[:, 0] * X_j[:, 1])
        )
        return y * eta - jnp.logaddexp(0.0, eta)

    def summarize_logistic(y: jnp.ndarray) -> jnp.ndarray:
        return (y @ Phi_j) / math.sqrt(N_LOG)

    def sim_logistic(key: jax.Array, theta: jnp.ndarray) -> jnp.ndarray:
        eta = (
            theta[:, 0:1]
            + theta[:, 1:2] * X_j[:, 0]
            + theta[:, 2:3] * X_j[:, 1]
            + theta[:, 3:4] * X_j[:, 2]
            + 0.35 * (theta[:, 1:2] * theta[:, 2:3]) * (X_j[:, 0] * X_j[:, 1])
        )
        return random.bernoulli(key, jax.nn.sigmoid(eta)).astype(jnp.float32)

    q0_spec = {"name": "q0", "family": "student_t", "df": 3.5, "loc": 0.0, "scale": 2.0}
    nom_spec = {"name": "nominal", "family": "normal", "loc": 0.0, "scale": 1.0}
    narrow_spec = {"name": "narrow", "family": "normal", "loc": 0.0, "scale": 0.55}

    # --- Matched simulation budget (3,000 steps x 256 = 768,000 simulations each!) ---
    N_STEPS_T1 = 3000
    t0 = time.perf_counter()
    aegis_nvp = init_realnvp(random.PRNGKey(101), dim=D_LOG, cond_dim=5, n_layers=6, hidden=128)
    opt_nvp = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(optax.cosine_decay_schedule(2.5e-3, N_STEPS_T1, alpha=0.05), weight_decay=1e-4),
    )
    st_nvp = opt_nvp.init(aegis_nvp)

    @jax.jit
    def step_aegis_nvp(params, opt_st, key):
        k1, k2 = random.split(key)
        th = sample_prior_jax(k1, q0_spec, 256, D_LOG)
        y = sim_logistic(k2, th)
        s = summarize_logistic(y)
        loss, grads = value_and_grad(lambda p: -jnp.mean(realnvp_log_prob(p, th, s, df=6.0)))(params)
        updates, opt_st = opt_nvp.update(grads, opt_st, params)
        return optax.apply_updates(params, updates), opt_st, loss

    key_tr = random.PRNGKey(1001)
    for _ in range(N_STEPS_T1):
        key_tr, k_s = random.split(key_tr)
        aegis_nvp, st_nvp, l_nvp = step_aegis_nvp(aegis_nvp, st_nvp, k_s)
    jax.block_until_ready(l_nvp)
    aegis_train_s = time.perf_counter() - t0
    aegis_n_params = count_params(aegis_nvp)
    print(f"  [Task1/2A] Aegis Layer-1 RealNVP ({aegis_n_params:,} params, {N_STEPS_T1*256:,} sims) trained in {aegis_train_s:.2f}s", flush=True)

    # Narrow-prior RealNVP for Task 2 comparison
    narrow_nvp = init_realnvp(random.PRNGKey(102), dim=D_LOG, cond_dim=5, n_layers=6, hidden=128)
    st_nar = opt_nvp.init(narrow_nvp)

    @jax.jit
    def step_narrow_nvp(params, opt_st, key):
        k1, k2 = random.split(key)
        th = sample_prior_jax(k1, narrow_spec, 256, D_LOG)
        y = sim_logistic(k2, th)
        s = summarize_logistic(y)
        loss, grads = value_and_grad(lambda p: -jnp.mean(realnvp_log_prob(p, th, s, df=6.0)))(params)
        updates, opt_st = opt_nvp.update(grads, opt_st, params)
        return optax.apply_updates(params, updates), opt_st, loss

    for _ in range(N_STEPS_T1):
        key_tr, k_s = random.split(key_tr)
        narrow_nvp, st_nar, l_nar = step_narrow_nvp(narrow_nvp, st_nar, k_s)
    jax.block_until_ready(l_nar)

    # Custom JAX OT-CFM baseline (matched 3,000 steps x 256 = 768,000 sims, matched capacity ~115k params with hidden=224!)
    t0 = time.perf_counter()
    bf_cfm = init_ot_cfm(random.PRNGKey(103), dim=D_LOG, cond_dim=5, hidden=224)
    opt_cfm = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(optax.cosine_decay_schedule(2.5e-3, N_STEPS_T1, alpha=0.05), weight_decay=1e-4),
    )
    st_cfm = opt_cfm.init(bf_cfm)

    @jax.jit
    def step_bf_cfm(params, opt_st, key):
        k1, k2, k3, k4 = random.split(key, 4)
        th1 = sample_prior_jax(k1, nom_spec, 256, D_LOG)
        y = sim_logistic(k2, th1)
        s = summarize_logistic(y)
        th0 = random.normal(k3, th1.shape)
        t = random.uniform(k4, (256,))
        xt = (1.0 - t[:, None]) * th0 + t[:, None] * th1
        loss, grads = value_and_grad(lambda p: jnp.mean((cfm_velocity(p, xt, t, s) - (th1 - th0)) ** 2))(params)
        updates, opt_st = opt_cfm.update(grads, opt_st, params)
        return optax.apply_updates(params, updates), opt_st, loss

    for _ in range(N_STEPS_T1):
        key_tr, k_s = random.split(key_tr)
        bf_cfm, st_cfm, l_cfm = step_bf_cfm(bf_cfm, st_cfm, k_s)
    jax.block_until_ready(l_cfm)
    bf_train_s = time.perf_counter() - t0
    bf_n_params = count_params(bf_cfm)
    print(f"  [Task1/2A] Custom JAX OT-CFM ({bf_n_params:,} params, {N_STEPS_T1*256:,} sims) trained in {bf_train_s:.2f}s", flush=True)

    # --- Task 1: Evaluate on 40 Held-Out ID Datasets (apples-to-apples timing including resampling!) ---
    N_ID = 40
    theta_true_id = sample_prior_jax(random.PRNGKey(20261), nom_spec, N_ID, D_LOG)
    y_id = sim_logistic(random.PRNGKey(20262), theta_true_id)
    s_id = summarize_logistic(y_id)

    @jax.jit
    def bf_infer_one(cond, key):
        return cfm_sample_heun(bf_cfm, key, cond, 2048, D_LOG, n_steps=16)

    @jax.jit
    def bf_infer_e2e(y_one, key):
        cond = summarize_logistic(y_one)
        return cfm_sample_heun(bf_cfm, key, cond, 2048, D_LOG, n_steps=16)

    @jax.jit
    def aegis_propose_and_score_nom(cond, y_one, key):
        draws, log_q = realnvp_sample_and_log_prob(aegis_nvp, key, cond, 2048, D_LOG, df=6.0)
        log_lik = jnp.sum(log_lik_logistic_pointwise(draws, y_one), axis=-1)
        log_pr = prior_logpdf_jax(draws, nom_spec)
        return draws, log_lik + log_pr - log_q

    @jax.jit
    def aegis_propose_and_score_nom_e2e(y_one, key):
        cond = summarize_logistic(y_one)
        draws, log_q = realnvp_sample_and_log_prob(aegis_nvp, key, cond, 2048, D_LOG, df=6.0)
        log_lik = jnp.sum(log_lik_logistic_pointwise(draws, y_one), axis=-1)
        log_pr = prior_logpdf_jax(draws, nom_spec)
        return draws, log_lik + log_pr - log_q

    _ = bf_infer_one(s_id[0], random.PRNGKey(1)).block_until_ready()
    _ = bf_infer_e2e(y_id[0], random.PRNGKey(1)).block_until_ready()
    _ = aegis_propose_and_score_nom(s_id[0], y_id[0], random.PRNGKey(1))[0].block_until_ready()
    _ = aegis_propose_and_score_nom_e2e(y_id[0], random.PRNGKey(1))[0].block_until_ready()

    @jax.jit
    def nuts_logistic_nom(y_one, key):
        def lp(th):
            return jnp.sum(log_lik_logistic_pointwise(th, y_one)) + prior_logpdf_jax(th, nom_spec)
        k_init, k_w, k_s = random.split(key, 3)
        pos0 = random.normal(k_init, (4, D_LOG)) * 0.4

        def one_ch(kw, ks, p0):
            wa = blackjax.window_adaptation(blackjax.nuts, lp)
            (st, prm), _ = wa.run(kw, p0, num_steps=400)
            ker = blackjax.nuts(lp, **prm).step
            _, sm = lax.scan(lambda s, k: (ker(k, s)[0], ker(k, s)[0].position), st, random.split(ks, 600))
            return sm

        return vmap(one_ch)(random.split(k_w, 4), random.split(k_s, 4), pos0).reshape(-1, D_LOG)

    @jax.jit
    def tier2_hmc_logistic_nom(y_one, init_pos, inv_mass, key):
        def lp(th):
            return jnp.sum(log_lik_logistic_pointwise(th, y_one)) + prior_logpdf_jax(th, nom_spec)
        return run_warm_preconditioned_hmc_with_diag(
            lp, key, init_pos, inv_mass, step_size=0.22, n_chains=8, n_burn=40, n_samples=256, n_leapfrog=6
        )

    _ = nuts_logistic_nom(y_id[0], random.PRNGKey(7)).block_until_ready()
    _ = tier2_hmc_logistic_nom(y_id[0], jnp.zeros((8, D_LOG)), jnp.ones(D_LOG) * 0.25, random.PRNGKey(8))[0].block_until_ready()

    t1_records = []
    for i in range(N_ID):
        ki = random.PRNGKey(3000 + i)
        th_true_i = np.asarray(theta_true_id[i], dtype=np.float64)

        t_n0 = time.perf_counter()
        nuts_draws = np.asarray(nuts_logistic_nom(y_id[i], ki).block_until_ready(), dtype=np.float64)
        nuts_ms = (time.perf_counter() - t_n0) * 1000.0
        nuts_mu = np.mean(nuts_draws, axis=0)

        t_b0 = time.perf_counter()
        bf_draws = np.asarray(bf_infer_one(s_id[i], ki).block_until_ready(), dtype=np.float64)
        bf_ms = (time.perf_counter() - t_b0) * 1000.0
        t_be0 = time.perf_counter()
        _ = bf_infer_e2e(y_id[i], ki).block_until_ready()
        bf_e2e_ms = (time.perf_counter() - t_be0) * 1000.0
        bf_w1 = marginal_w1(bf_draws, nuts_draws)
        bf_rmse = float(np.sqrt(np.mean((np.mean(bf_draws, axis=0) - nuts_mu) ** 2)))
        q_lo, q_hi = np.quantile(bf_draws, [0.025, 0.975], axis=0)
        bf_cov = float(np.mean((th_true_i >= q_lo) & (th_true_i <= q_hi)))

        # Aegis-ABI Layer 1 + Layer 2: measure BOTH cached-summary AND end-to-end-from-observations clocks!
        t_a0 = time.perf_counter()
        raw_draws_j, lw_j = aegis_propose_and_score_nom(s_id[i], y_id[i], ki)
        raw_draws = np.asarray(raw_draws_j.block_until_ready(), dtype=np.float64)
        lw = np.asarray(lw_j.block_until_ready(), dtype=np.float64)
        cert = joint_local_certificate(lw, k_threshold=K_THRESH, ess_frac_threshold=ESS_FRAC_THRESH, min_ess=MIN_ESS_ABS)
        k_hat = float(cert["k_hat"])
        ess_frac = float(cert["ess_frac"])
        raw_ess_frac = float(cert["raw_ess_frac"])
        w_s = cert["w_smooth"]
        tier = int(cert["tier"])
        rng_res = np.random.default_rng(4000 + i)
        t2_acc = float("nan")
        t2_rhat = float("nan")
        t2_div = 0
        t2_init_status = "tier1"
        aegis_status = "accepted_tier1"

        if tier == 1:
            idx_r = rng_res.choice(raw_draws.shape[0], size=2048, replace=True, p=w_s)
            res_draws = raw_draws[idx_r]
            aegis_ms = (time.perf_counter() - t_a0) * 1000.0
            aegis_w1 = marginal_w1(raw_draws, nuts_draws, est_weights=w_s)
            aegis_w1_resampled = marginal_w1(res_draws, nuts_draws)
            aegis_mu = np.sum(w_s[:, None] * raw_draws, axis=0)
            aegis_rmse = float(np.sqrt(np.mean((aegis_mu - nuts_mu) ** 2)))
            t_ae0 = time.perf_counter()
            rd_e_j, lw_e_j = aegis_propose_and_score_nom_e2e(y_id[i], ki)
            rd_e = np.asarray(rd_e_j.block_until_ready(), dtype=np.float64)
            lw_e = np.asarray(lw_e_j.block_until_ready(), dtype=np.float64)
            cert_e = joint_local_certificate(lw_e, k_threshold=K_THRESH, ess_frac_threshold=ESS_FRAC_THRESH, min_ess=MIN_ESS_ABS)
            _ = rd_e[np.random.default_rng(4000 + i).choice(rd_e.shape[0], size=2048, replace=True, p=cert_e["w_smooth"])]
            aegis_e2e_ms = (time.perf_counter() - t_ae0) * 1000.0
        else:
            fb_starts = np.asarray(sample_prior_jax(random.PRNGKey(4500 + i), q0_spec, 16, D_LOG), dtype=np.float64)
            esc = run_tier2_hmc_or_refuse(
                raw_draws,
                w_s,
                8,
                rng_res,
                lambda p0, im: tier2_hmc_logistic_nom(
                    y_id[i], jnp.asarray(p0, dtype=jnp.float32), jnp.asarray(im, dtype=jnp.float32), ki
                ),
                fallback_samples=fb_starts,
                var_clip=(0.02, 2.0),
            )
            t2_init_status = esc["init_status"]
            aegis_status = esc["status"]
            if esc["refused"]:
                aegis_ms = (time.perf_counter() - t_a0) * 1000.0
                aegis_e2e_ms = aegis_ms
                res_draws = None
                aegis_w1 = None
                aegis_w1_resampled = None
                aegis_rmse = None
            else:
                chains_j, acc_j, div_j = esc["hmc_output"]
                chains_np = np.asarray(chains_j.block_until_ready(), dtype=np.float64)
                res_draws = chains_np.reshape(-1, D_LOG)
                aegis_ms = (time.perf_counter() - t_a0) * 1000.0
                # End-to-end Tier-2 clock including raw observation summary encoding
                t_ae0 = time.perf_counter()
                rd_e_j, lw_e_j = aegis_propose_and_score_nom_e2e(y_id[i], ki)
                rd_e = np.asarray(rd_e_j.block_until_ready(), dtype=np.float64)
                lw_e = np.asarray(lw_e_j.block_until_ready(), dtype=np.float64)
                cert_e = joint_local_certificate(lw_e, k_threshold=K_THRESH, ess_frac_threshold=ESS_FRAC_THRESH, min_ess=MIN_ESS_ABS)
                esc_e = run_tier2_hmc_or_refuse(
                    rd_e,
                    cert_e["w_smooth"],
                    8,
                    np.random.default_rng(4000 + i),
                    lambda p0, im: tier2_hmc_logistic_nom(
                        y_id[i], jnp.asarray(p0, dtype=jnp.float32), jnp.asarray(im, dtype=jnp.float32), ki
                    )[0].block_until_ready(),
                    fallback_samples=fb_starts,
                    var_clip=(0.02, 2.0),
                )
                aegis_e2e_ms = (time.perf_counter() - t_ae0) * 1000.0
                if esc_e["refused"]:
                    aegis_status = "failed_zero_mass"
                    t2_init_status = "failed_zero_mass"
                    res_draws = None
                    aegis_w1 = None
                    aegis_w1_resampled = None
                    aegis_rmse = None
                else:
                    t2_acc = float(acc_j)
                    t2_div = int(div_j)
                    t2_rhat = split_rhat(chains_np)
                    aegis_w1 = marginal_w1(res_draws, nuts_draws)
                    aegis_w1_resampled = aegis_w1
                    aegis_rmse = float(np.sqrt(np.mean((np.mean(res_draws, axis=0) - nuts_mu) ** 2)))

        if res_draws is not None:
            q_lo_a, q_hi_a = np.quantile(res_draws, [0.025, 0.975], axis=0)
            aegis_cov = float(np.mean((th_true_i >= q_lo_a) & (th_true_i <= q_hi_a)))
        else:
            aegis_cov = None
        l1_only_w1 = marginal_w1(raw_draws, nuts_draws)

        q_lo_n, q_hi_n = np.quantile(nuts_draws, [0.025, 0.975], axis=0)
        nuts_cov = float(np.mean((th_true_i >= q_lo_n) & (th_true_i <= q_hi_n)))

        t1_records.append({
            "dataset_id": i,
            "status": aegis_status,
            "bf_w1": bf_w1, "bf_rmse": bf_rmse, "bf_cov95": bf_cov,
            "bf_ms": bf_ms, "bf_e2e_ms": bf_e2e_ms,
            "l1_only_w1": l1_only_w1,
            "aegis_w1": aegis_w1, "aegis_w1_resampled": aegis_w1_resampled,
            "aegis_rmse": aegis_rmse, "aegis_cov95": aegis_cov,
            "aegis_ms": aegis_ms, "aegis_e2e_ms": aegis_e2e_ms, "k_hat": k_hat,
            "ess_pct": ess_frac * 100.0, "raw_ess_pct": raw_ess_frac * 100.0,
            "tier": tier, "t2_init_status": t2_init_status,
            "t2_acc": t2_acc, "t2_rhat": t2_rhat, "t2_div": t2_div,
            "nuts_cov95": nuts_cov, "nuts_ms": nuts_ms,
        })

    t2_recs = [r for r in t1_records if r["tier"] == 2 and r["status"] != "failed_zero_mass"]
    valid_aegis_w1 = [r["aegis_w1"] for r in t1_records if r["aegis_w1"] is not None]
    valid_aegis_w1_res = [r["aegis_w1_resampled"] for r in t1_records if r["aegis_w1_resampled"] is not None]
    valid_aegis_rmse = [r["aegis_rmse"] for r in t1_records if r["aegis_rmse"] is not None]
    valid_aegis_cov = [r["aegis_cov95"] for r in t1_records if r["aegis_cov95"] is not None]
    t1_summary = {
        "n_datasets": N_ID,
        "neural_n_draws": 2048,
        "nuts_n_draws": 2400,
        "aegis_n_params": aegis_n_params,
        "bf_n_params": bf_n_params,
        "train_sims": N_STEPS_T1 * 256,
        "bf_mean_w1": float(np.mean([r["bf_w1"] for r in t1_records])),
        "bf_mean_rmse": float(np.mean([r["bf_rmse"] for r in t1_records])),
        "bf_cov95": float(np.mean([r["bf_cov95"] for r in t1_records])),
        "bf_median_ms": float(np.median([r["bf_ms"] for r in t1_records])),
        "bf_median_e2e_ms": float(np.median([r["bf_e2e_ms"] for r in t1_records])),
        "l1_only_mean_w1": float(np.mean([r["l1_only_w1"] for r in t1_records])),
        "aegis_mean_w1": float(np.mean(valid_aegis_w1)) if valid_aegis_w1 else None,
        "aegis_mean_w1_resampled": float(np.mean(valid_aegis_w1_res)) if valid_aegis_w1_res else None,
        "aegis_mean_rmse": float(np.mean(valid_aegis_rmse)) if valid_aegis_rmse else None,
        "aegis_cov95": float(np.mean(valid_aegis_cov)) if valid_aegis_cov else None,
        "aegis_median_ms": float(np.median([r["aegis_ms"] for r in t1_records])),
        "aegis_median_e2e_ms": float(np.median([r["aegis_e2e_ms"] for r in t1_records])),
        "aegis_t2_ms_min": float(min(r["aegis_ms"] for r in t2_recs)) if t2_recs else 0.0,
        "aegis_t2_ms_max": float(max(r["aegis_ms"] for r in t2_recs)) if t2_recs else 0.0,
        "aegis_t2_e2e_ms_min": float(min(r["aegis_e2e_ms"] for r in t2_recs)) if t2_recs else 0.0,
        "aegis_t2_e2e_ms_max": float(max(r["aegis_e2e_ms"] for r in t2_recs)) if t2_recs else 0.0,
        "aegis_t2_mean_acc": float(np.mean([r["t2_acc"] for r in t2_recs])) if t2_recs else float("nan"),
        "aegis_t2_max_rhat": float(np.max([r["t2_rhat"] for r in t2_recs])) if t2_recs else float("nan"),
        "aegis_median_khat": float(np.median([r["k_hat"] for r in t1_records])),
        "aegis_median_ess_pct": float(np.median([r["ess_pct"] for r in t1_records])),
        "aegis_tier1_pct": float(100.0 * np.mean([r["tier"] == 1 for r in t1_records])),
        "aegis_tier1_count": int(sum(r["tier"] == 1 for r in t1_records)),
        "nuts_cov95": float(np.mean([r["nuts_cov95"] for r in t1_records])),
        "nuts_median_ms": float(np.median([r["nuts_ms"] for r in t1_records])),
        "aegis_train_s": aegis_train_s,
        "bf_train_s": bf_train_s,
    }
    def _fmt_opt(val: Optional[float], spec: str = ".4f") -> str:
        return format(val, spec) if (val is not None and np.isfinite(val)) else "None"

    print(
        f"  [Task1] Custom OT-CFM W1={_fmt_opt(t1_summary['bf_mean_w1'])} (cached={_fmt_opt(t1_summary['bf_median_ms'], '.2f')}ms, e2e={_fmt_opt(t1_summary['bf_median_e2e_ms'], '.2f')}ms) | "
        f"Aegis W1={_fmt_opt(t1_summary['aegis_mean_w1'])} (resamp={_fmt_opt(t1_summary['aegis_mean_w1_resampled'])}, "
        f"cached={_fmt_opt(t1_summary['aegis_median_ms'], '.2f')}ms, e2e={_fmt_opt(t1_summary['aegis_median_e2e_ms'], '.2f')}ms, Tier1={t1_summary['aegis_tier1_count']}/{N_ID}, "
        f"T2 max Rhat={_fmt_opt(t1_summary['aegis_t2_max_rhat'], '.3f')}) | NUTS 2400-draw ({_fmt_opt(t1_summary['nuts_median_ms'], '.1f')}ms)",
        flush=True,
    )

    # --- Task 2A: 12 Unseen Priors + Extreme OOS + Kallioinen + PSIS-LOO (Tractable 4D, 3 datasets) ---
    priors_12 = build_12_priors()
    oos_spec = {"name": "extreme_oos", "family": "normal", "loc": 9.0, "scale": 0.5}

    th_2a_list = [jnp.asarray([0.4, 1.0, 0.5, 0.7]), jnp.asarray([-0.3, 0.8, -0.6, 0.4]), jnp.asarray([0.2, -0.9, 0.7, -0.5])]
    y_2a_list = [sim_logistic(random.PRNGKey(5000 + k), th[None, :])[0] for k, th in enumerate(th_2a_list)]
    s_2a_list = [summarize_logistic(y) for y in y_2a_list]

    # Measure cached cloud generation + likelihood scoring setup time transparently (M7!)
    aegis_base_2a = []
    narrow_base_2a = []
    bf_unret_2a = []
    t_cache_2a_0 = time.perf_counter()
    for k in range(3):
        dr_a, lq_a = realnvp_sample_and_log_prob(aegis_nvp, random.PRNGKey(5100 + k), s_2a_list[k], 4096, D_LOG, df=6.0)
        ll_mat_a = np.asarray(log_lik_logistic_pointwise(dr_a, y_2a_list[k]).block_until_ready(), dtype=np.float64)
        aegis_base_2a.append((np.asarray(dr_a, dtype=np.float64), np.asarray(lq_a, dtype=np.float64), ll_mat_a))
    aegis_2a_cache_setup_s = time.perf_counter() - t_cache_2a_0

    for k in range(3):
        dr_n, lq_n = realnvp_sample_and_log_prob(narrow_nvp, random.PRNGKey(5200 + k), s_2a_list[k], 4096, D_LOG, df=6.0)
        narrow_base_2a.append((
            np.asarray(dr_n, dtype=np.float64),
            np.asarray(lq_n, dtype=np.float64),
            np.asarray(prior_logpdf_jax(dr_n, narrow_spec), dtype=np.float64),
        ))
        bf_unret_2a.append(np.asarray(cfm_sample_heun(bf_cfm, random.PRNGKey(5300 + k), s_2a_list[k], 2048, D_LOG, 16), dtype=np.float64))

    @jax.jit
    def nuts_logistic_any(y_one, fam_id, p1, p2, p3, init_pos, key):
        def lp(th):
            return jnp.sum(log_lik_logistic_pointwise(th, y_one)) + prior_logpdf_param_jax(th, fam_id, p1, p2, p3)
        k_w, k_s = random.split(key)

        def one_ch(kw, ks, p0):
            wa = blackjax.window_adaptation(blackjax.nuts, lp)
            (st, prm), _ = wa.run(kw, p0, num_steps=350)
            ker = blackjax.nuts(lp, **prm).step
            _, sm = lax.scan(lambda s, k: (ker(k, s)[0], ker(k, s)[0].position), st, random.split(ks, 500))
            return sm

        return vmap(one_ch)(random.split(k_w, 4), random.split(k_s, 4), init_pos).reshape(-1, D_LOG)

    @jax.jit
    def tier2_hmc_logistic_any(y_one, fam_id, p1, p2, p3, init_pos, inv_mass, key):
        def lp(th):
            return jnp.sum(log_lik_logistic_pointwise(th, y_one)) + prior_logpdf_param_jax(th, fam_id, p1, p2, p3)
        return run_warm_preconditioned_hmc(lp, key, init_pos, inv_mass, step_size=0.18, n_chains=8, n_burn=40, n_samples=160, n_leapfrog=6)

    opt_p2a = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(optax.cosine_decay_schedule(2.5e-3, 1800, alpha=0.05), weight_decay=1e-4),
    )

    @jax.jit
    def step_cfm_2a_pool(params, opt_st, th_pool, key):
        k1, k2, k3, k4 = random.split(key, 4)
        th1 = th_pool[random.randint(k1, (256,), 0, th_pool.shape[0])]
        y_s = sim_logistic(k2, th1)
        s_s = summarize_logistic(y_s)
        th0 = random.normal(k3, th1.shape)
        t = random.uniform(k4, (256,))
        xt = (1.0 - t[:, None]) * th0 + t[:, None] * th1
        loss, grads = value_and_grad(lambda p: jnp.mean((cfm_velocity(p, xt, t, s_s) - (th1 - th0)) ** 2))(params)
        upd, opt_st = opt_p2a.update(grads, opt_st, params)
        return optax.apply_updates(params, upd), opt_st, loss

    @jax.jit
    def cfm_sample_2a(params, s_one, key):
        return cfm_sample_heun(params, key, s_one, 2048, D_LOG, 16)

    bf_retrain_times: List[float] = []
    t2a_rows = []
    aegis_2a_total_reweight_s = 0.0
    aegis_2a_total_e2e_s = aegis_2a_cache_setup_s

    for p_idx, spec in enumerate(priors_12 + [oos_spec]):
        is_oos = spec["name"] == "extreme_oos"
        fid, p1, p2, p3 = spec_to_params(spec)
        fid_j, p1_j, p2_j, p3_j = jnp.int32(fid), jnp.float32(p1), jnp.float32(p2), jnp.float32(p3)
        w1_aegis_psis_l, w1_aegis_pol_l, w1_naive_l, w1_bf_unret_l = [], [], [], []
        pol_status_l = []
        k_aegis_l, ess_aegis_l, raw_ess_aegis_l, k_naive_l, ess_naive_l = [], [], [], [], []
        reweight_ms_l, e2e_ms_l = [], []
        gt_loo_val, aegis_loo_val = None, None
        n_rep = 1 if is_oos else 3
        nuts_cache = []

        for k in range(n_rep):
            y_k = y_2a_list[k]
            init_p = jnp.full((4, D_LOG), spec.get("loc", 0.0), dtype=jnp.float32) + random.normal(random.PRNGKey(6000 + p_idx * 10 + k), (4, D_LOG)) * 0.3
            if spec["family"] == "truncated_normal":
                init_p = jnp.maximum(init_p, spec["low"] + 0.35)
            nuts_gt = np.asarray(
                nuts_logistic_any(y_k, fid_j, p1_j, p2_j, p3_j, init_p, random.PRNGKey(6100 + p_idx * 10 + k)).block_until_ready(),
                dtype=np.float64,
            )
            nuts_cache.append(nuts_gt)

            t_rw0 = time.perf_counter()
            dr_a, lq_a, ll_mat_a = aegis_base_2a[k]
            lp_new_a = np.asarray(prior_logpdf_jax(jnp.asarray(dr_a), spec), dtype=np.float64)
            # Do NOT mask NaN/+inf into -inf; let joint_local_certificate inspect raw log weights directly
            lw_a = np.sum(ll_mat_a, axis=1) + lp_new_a - lq_a
            cert_a = joint_local_certificate(lw_a, k_threshold=K_THRESH, ess_frac_threshold=ESS_FRAC_THRESH, min_ess=MIN_ESS_ABS)
            rw_ms = (time.perf_counter() - t_rw0) * 1000.0
            reweight_ms_l.append(rw_ms)

            w_a = cert_a["w_smooth"]
            w1_psis = marginal_w1(dr_a, nuts_gt, est_weights=w_a) if np.sum(w_a) > 0 else None
            k_a = float(cert_a["k_hat"])
            ess_a = float(cert_a["ess_pct"])
            raw_ess_a = float(cert_a["raw_ess_pct"])
            w1_pol = w1_psis
            pol_status = "accepted_tier1" if not cert_a["escalate"] else ("bypassed_oos_diagnostic" if is_oos else "escalated_tier2")

            t_hmc_ms = 0.0
            # Note: is_oos (finite-sample overlap stress test) intentionally bypasses Tier-2 HMC purely to inspect Layer-2 diagnostics
            if (not is_oos) and cert_a["escalate"]:
                t_h0 = time.perf_counter()
                rng_p = np.random.default_rng(7000 + p_idx * 10 + k)
                fb_2a = np.asarray(sample_prior_jax(random.PRNGKey(7500 + p_idx * 10 + k), q0_spec, 16, D_LOG), dtype=np.float64)

                def _run_2a_hmc(p0_np, im_np):
                    init_hmc = jnp.asarray(p0_np, dtype=jnp.float32)
                    inv_m = jnp.asarray(im_np, dtype=jnp.float32)
                    if spec["family"] == "truncated_normal":
                        init_hmc = jnp.maximum(init_hmc, spec["low"] + 0.15)
                    return np.asarray(
                        tier2_hmc_logistic_any(y_k, fid_j, p1_j, p2_j, p3_j, init_hmc, inv_m, random.PRNGKey(7100 + p_idx * 10 + k)).block_until_ready(),
                        dtype=np.float64,
                    )

                esc_2a = run_tier2_hmc_or_refuse(
                    dr_a, w_a, 8, rng_p, _run_2a_hmc, fallback_samples=fb_2a, var_clip=(0.02, 2.0)
                )
                if not esc_2a["refused"]:
                    t_hmc_ms = (time.perf_counter() - t_h0) * 1000.0
                    w1_pol = marginal_w1(esc_2a["hmc_output"], nuts_gt)
                    pol_status = "accepted_tier2"
                else:
                    w1_pol = None
                    pol_status = esc_2a["status"]

            t_loo_ms = 0.0
            if k == 0 and not is_oos:
                gt_ll = np.asarray(log_lik_logistic_pointwise(jnp.asarray(nuts_gt), y_k), dtype=np.float64)
                gt_loo_val = psis_loo(gt_ll)["elpd_loo"]
                t_l0 = time.perf_counter()
                aegis_loo_val = psis_loo(ll_mat_a, sample_weights=w_a)["elpd_loo"]
                t_loo_ms = (time.perf_counter() - t_l0) * 1000.0

            e2e_ms_l.append(rw_ms + t_hmc_ms + t_loo_ms)

            dr_n, _, lp_nar = narrow_base_2a[k]
            lp_new_n = np.asarray(prior_logpdf_jax(jnp.asarray(dr_n), spec), dtype=np.float64)
            lw_n = lp_new_n - lp_nar
            res_n = psis_log_weights(lw_n)
            w1_naive = marginal_w1(dr_n, nuts_gt, est_weights=res_n["w_smooth"]) if np.sum(res_n["w_smooth"]) > 0 else float("nan")

            w1_bf_u = marginal_w1(bf_unret_2a[k], nuts_gt)

            w1_aegis_psis_l.append(w1_psis)
            w1_aegis_pol_l.append(w1_pol)
            pol_status_l.append(pol_status)
            w1_naive_l.append(w1_naive)
            w1_bf_unret_l.append(w1_bf_u)
            k_aegis_l.append(k_a)
            ess_aegis_l.append(ess_a)
            raw_ess_aegis_l.append(raw_ess_a)
            k_naive_l.append(float(res_n["k_hat"]))
            ess_naive_l.append(float(res_n["ess_pct"]))

        if not is_oos:
            aegis_2a_total_reweight_s += sum(reweight_ms_l) / 1000.0
            aegis_2a_total_e2e_s += sum(e2e_ms_l) / 1000.0

        bf_ret_w1 = None
        if not is_oos:
            t_r0 = time.perf_counter()
            cfm_p = init_ot_cfm(random.PRNGKey(8000 + p_idx), dim=D_LOG, cond_dim=5, hidden=128)
            st_p = opt_p2a.init(cfm_p)
            th_pool = sample_prior_jax(random.PRNGKey(8500 + p_idx), spec, 8192, D_LOG)
            k_r = random.PRNGKey(8100 + p_idx)
            for _ in range(1800):
                k_r, ks = random.split(k_r)
                cfm_p, st_p, lp_v = step_cfm_2a_pool(cfm_p, st_p, th_pool, ks)
            jax.block_until_ready(lp_v)
            bf_retrain_times.append(time.perf_counter() - t_r0)

            w1_ret_list = []
            for k in range(3):
                dr_bf = np.asarray(cfm_sample_2a(cfm_p, s_2a_list[k], random.PRNGKey(8200 + p_idx * 10 + k)).block_until_ready(), dtype=np.float64)
                w1_ret_list.append(marginal_w1(dr_bf, nuts_cache[k]))
            bf_ret_w1 = float(np.mean(w1_ret_list))

        valid_psis_2a = [v for v in w1_aegis_psis_l if v is not None and np.isfinite(v)]
        valid_pol_2a = [v for v in w1_aegis_pol_l if v is not None and np.isfinite(v)]
        aegis_psis_w1_mean = float(np.mean(valid_psis_2a)) if valid_psis_2a else None
        aegis_pol_w1_mean = float(np.mean(valid_pol_2a)) if valid_pol_2a else None
        refused_2a_cnt = int(sum(st == "failed_zero_mass" for st in pol_status_l))
        print(
            f"    [2A {spec['name']:18s}] Aegis Pol W1={_fmt_opt(aegis_pol_w1_mean)} (PSIS={_fmt_opt(aegis_psis_w1_mean)}, "
            f"k={np.mean(k_aegis_l):.2f}, ESS={np.mean(ess_aegis_l):.1f}%, ref={refused_2a_cnt}/3) | Naive={np.mean(w1_naive_l):.4f} | "
            f"CFM-Ret={_fmt_opt(bf_ret_w1)}",
            flush=True,
        )

        t2a_rows.append({
            "setting": "tractable_4d",
            "prior": spec["name"],
            "is_oos": is_oos,
            "bf_retrain_w1": bf_ret_w1,
            "bf_unretrained_w1": float(np.mean(w1_bf_unret_l)),
            "naive_fixed_w1": float(np.mean(w1_naive_l)),
            "naive_khat": float(np.mean(k_naive_l)),
            "naive_ess_pct": float(np.mean(ess_naive_l)),
            "aegis_psis_w1": aegis_psis_w1_mean,
            "aegis_polished_w1": aegis_pol_w1_mean,
            "aegis_refused_count": refused_2a_cnt,
            "aegis_statuses": list(pol_status_l),
            "aegis_khat": float(np.mean(k_aegis_l)),
            "aegis_ess_pct": float(np.mean(ess_aegis_l)),
            "aegis_raw_ess_pct": float(np.mean(raw_ess_aegis_l)),
            "aegis_reweight_ms": float(np.mean(reweight_ms_l)),
            "aegis_e2e_ms": float(np.mean(e2e_ms_l)),
            "gt_elpd_loo": gt_loo_val,
            "aegis_elpd_loo": aegis_loo_val,
        })

    # Kallioinen power-scaling conflict diagnostic on dataset 0
    t_kal0 = time.perf_counter()
    dr_a0, lq_a0, ll_a0 = aegis_base_2a[0]
    ll_sum0 = np.sum(ll_a0, axis=1)
    lp_nom0 = np.asarray(prior_logpdf_jax(jnp.asarray(dr_a0), nom_spec), dtype=np.float64)
    lp_conf0 = np.asarray(prior_logpdf_jax(jnp.asarray(dr_a0), priors_12[1]), dtype=np.float64)
    kal_base = kallioinen_power_scaling(dr_a0, lp_nom0, base_log_weights=ll_sum0 + lp_nom0 - lq_a0)["sensitivity_score"]
    kal_conf = kallioinen_power_scaling(dr_a0, lp_conf0, base_log_weights=ll_sum0 + lp_conf0 - lq_a0)["sensitivity_score"]
    kal_ms_2a = (time.perf_counter() - t_kal0) * 1000.0

    # --- Task 2B: Intractable-Likelihood 3D Latent Simulator (UNCLIPPED q_0, 5 TEST DATASETS! M3) ---
    print("  [Task2B] Training 3D Intractable Latent Simulator (Unclipped Student-t q_0 + 1D MDN)...", flush=True)
    D_LAT = 3
    N_LAT = 25
    N_DS_2B = 5
    q0_3d = {"name": "q0_3d", "family": "student_t", "df": 3.5, "loc": 0.0, "scale": 2.0}
    narrow_3d = {"name": "narrow_3d", "family": "normal", "loc": 0.0, "scale": 0.55}

    def sim_latent_3d(key: jax.Array, theta: jnp.ndarray) -> jnp.ndarray:
        k1, k2 = random.split(key)
        z = random.normal(k1, (theta.shape[0], N_LAT))
        mu = theta[:, 0:1]
        # Bounded log-scale link sigma(theta_2) = exp(clip(0.5*theta_2, -2.5, 2.5)), identical in simulator & oracle
        sigma = jnp.exp(jnp.clip(0.5 * theta[:, 1:2], -2.5, 2.5))
        gamma = theta[:, 2:3]
        mean_y = mu + 0.6 * gamma * sigma * (z * z - 1.0)
        std_y = sigma * jnp.exp(0.25 * z)
        return mean_y + std_y * random.normal(k2, (theta.shape[0], N_LAT))

    def summarize_latent_3d(y: jnp.ndarray) -> jnp.ndarray:
        q10 = jnp.quantile(y, 0.10, axis=-1)
        q25 = jnp.quantile(y, 0.25, axis=-1)
        q50 = jnp.quantile(y, 0.50, axis=-1)
        q75 = jnp.quantile(y, 0.75, axis=-1)
        q90 = jnp.quantile(y, 0.90, axis=-1)
        iqr = jnp.maximum(q75 - q25, 1e-4)
        skew_r = (q90 + q10 - 2.0 * q50) / jnp.maximum(q90 - q10, 1e-4)
        tail_r = (q90 - q10) / iqr
        return jnp.stack([
            jnp.arcsinh(q50), jnp.log(iqr), jnp.arcsinh(q25), jnp.arcsinh(q75),
            jnp.arcsinh(q10), jnp.arcsinh(q90), skew_r, jnp.log(jnp.maximum(tail_r, 0.5))
        ], axis=-1)

    gh_x, gh_w = np.polynomial.hermite.hermgauss(64)
    gh_z = jnp.asarray(np.sqrt(2.0) * gh_x, dtype=jnp.float32)
    gh_logw = jnp.asarray(np.log(gh_w / np.sqrt(np.pi)), dtype=jnp.float32)

    def oracle_loglik_latent_pw(theta: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
        mu = theta[..., 0:1, None]
        sigma = jnp.exp(jnp.clip(0.5 * theta[..., 1:2, None], -2.5, 2.5))
        gamma = theta[..., 2:3, None]
        mean_y = mu + 0.6 * gamma * sigma * (gh_z[None, :] ** 2 - 1.0)
        std_y = sigma * jnp.exp(0.25 * gh_z[None, :])
        y_exp = y[..., None]
        ll_z = -0.5 * math.log(2.0 * math.pi) - jnp.log(std_y) - 0.5 * ((y_exp - mean_y) / std_y) ** 2
        return jsp.logsumexp(ll_z + gh_logw, axis=-1)

    t0_2b = time.perf_counter()
    nvp_3d = init_realnvp(random.PRNGKey(9001), dim=D_LAT, cond_dim=8, n_layers=6, hidden=128)
    mdn_3d = init_mlp(random.PRNGKey(9002), [D_LAT, 128, 128, 24])
    opt_3d = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(optax.cosine_decay_schedule(2.5e-3, 5500, alpha=0.05), weight_decay=1e-4),
    )
    st_3d = opt_3d.init((nvp_3d, mdn_3d))

    def mdn_logpdf(mdn_p, y_obs_1d: jnp.ndarray, theta: jnp.ndarray) -> jnp.ndarray:
        out = apply_mlp(mdn_p, theta)
        logits, mus, log_sds = jnp.split(out, 3, axis=-1)
        log_pis = jax.nn.log_softmax(logits, axis=-1)
        sds = jnp.exp(jnp.clip(log_sds, -3.0, 2.5))
        diff = (y_obs_1d[..., :, None] - mus[..., None, :]) / sds[..., None, :]
        comp_lp = -0.5 * math.log(2.0 * math.pi) - jnp.log(sds[..., None, :]) - 0.5 * diff * diff
        return jsp.logsumexp(log_pis[..., None, :] + comp_lp, axis=-1)

    @jax.jit
    def step_3d(both_p, opt_st, key):
        k1, k2 = random.split(key)
        # TRUE UNCLIPPED Student-t_{3.5}(0, 2^2) reference prior (fixes M3 boundary-clip mismatch!)
        th = sample_prior_jax(k1, q0_3d, 256, D_LAT)
        y = sim_latent_3d(k2, th)
        s = summarize_latent_3d(y)

        def loss_fn(bp):
            p_nvp, p_mdn = bp
            l_post = -jnp.mean(realnvp_log_prob(p_nvp, th, s, df=6.0))
            l_mdn = -jnp.mean(mdn_logpdf(p_mdn, y, th))
            return l_post + l_mdn

        loss, grads = value_and_grad(loss_fn)(both_p)
        upd, opt_st = opt_3d.update(grads, opt_st, both_p)
        return optax.apply_updates(both_p, upd), opt_st, loss

    k_3d = random.PRNGKey(9100)
    both_p = (nvp_3d, mdn_3d)
    for _ in range(5500):
        k_3d, ks = random.split(k_3d)
        both_p, st_3d, l_3d = step_3d(both_p, st_3d, ks)
    jax.block_until_ready(l_3d)
    nvp_3d, mdn_3d = both_p
    train_2b_s = time.perf_counter() - t0_2b
    print(f"  [Task2B] Trained 3D RealNVP + 1D MDN in {train_2b_s:.1f}s (loss={float(l_3d):.3f})", flush=True)

    nar_3d = init_realnvp(random.PRNGKey(9003), dim=D_LAT, cond_dim=8, n_layers=6, hidden=128)
    opt_n3 = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(optax.cosine_decay_schedule(2.5e-3, 2500, alpha=0.05), weight_decay=1e-4),
    )
    st_n3 = opt_n3.init(nar_3d)

    @jax.jit
    def step_n3(p, ost, key):
        k1, k2 = random.split(key)
        th = sample_prior_jax(k1, narrow_3d, 256, D_LAT)
        s = summarize_latent_3d(sim_latent_3d(k2, th))
        loss, grads = value_and_grad(lambda pp: -jnp.mean(realnvp_log_prob(pp, th, s, df=6.0)))(p)
        upd, ost = opt_n3.update(grads, ost, p)
        return optax.apply_updates(p, upd), ost, loss

    for _ in range(2500):
        k_3d, ks = random.split(k_3d)
        nar_3d, st_n3, _ = step_n3(nar_3d, st_n3, ks)

    # 5 diverse independent test observations for Task 2B (fixes M3 single-dataset critique!)
    th_2b_list = jnp.asarray([
        [0.6, 0.2, 0.7],
        [-0.5, -0.3, -0.6],
        [0.3, 0.5, -0.4],
        [-0.2, -0.1, 0.8],
        [0.7, -0.4, 0.2],
    ], dtype=jnp.float32)
    y_2b_list = [sim_latent_3d(random.PRNGKey(9200 + d_i), th_2b_list[d_i : d_i + 1])[0] for d_i in range(N_DS_2B)]
    s_2b_list = [summarize_latent_3d(y[None, :])[0] for y in y_2b_list]

    t_c2b_0 = time.perf_counter()
    aegis_base_2b = []
    for d_i in range(N_DS_2B):
        dr_a, _ = realnvp_sample_and_log_prob(nvp_3d, random.PRNGKey(9210 + d_i), s_2b_list[d_i], 4096, D_LAT, df=6.0)
        lq0_np = np.asarray(prior_logpdf_jax(dr_a, q0_3d), dtype=np.float64)
        mdn_ll = np.asarray(mdn_logpdf(mdn_3d, jnp.broadcast_to(y_2b_list[d_i][None, :], (4096, N_LAT)), dr_a).block_until_ready(), dtype=np.float64)
        aegis_base_2b.append((dr_a, np.asarray(dr_a, dtype=np.float64), lq0_np, mdn_ll))
    aegis_2b_cache_setup_s = time.perf_counter() - t_c2b_0

    narrow_base_2b = []
    for d_i in range(N_DS_2B):
        dr_n, _ = realnvp_sample_and_log_prob(nar_3d, random.PRNGKey(9220 + d_i), s_2b_list[d_i], 4096, D_LAT, df=6.0)
        lnar_np = np.asarray(prior_logpdf_jax(dr_n, narrow_3d), dtype=np.float64)
        narrow_base_2b.append((dr_n, np.asarray(dr_n, dtype=np.float64), lnar_np))

    @jax.jit
    def nuts_latent3d_any(y_one, fam_id, p1, p2, p3, init_pos, key):
        def lp(th):
            return jnp.sum(oracle_loglik_latent_pw(th, y_one)) + prior_logpdf_param_jax(th, fam_id, p1, p2, p3)
        k_w, k_s = random.split(key)

        def one_ch(kw, ks, p0):
            wa = blackjax.window_adaptation(blackjax.nuts, lp)
            (st, prm), _ = wa.run(kw, p0, num_steps=350)
            ker = blackjax.nuts(lp, **prm).step
            _, sm = lax.scan(lambda s, k: (ker(k, s)[0], ker(k, s)[0].position), st, random.split(ks, 500))
            return sm

        return vmap(one_ch)(random.split(k_w, 4), random.split(k_s, 4), init_pos).reshape(-1, D_LAT)

    opt_c3 = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(optax.cosine_decay_schedule(2.5e-3, 1800, alpha=0.05), weight_decay=1e-4),
    )

    @jax.jit
    def step_cfm_2b_pool(p, ost, th_pool, key):
        k1, k2, k3, k4 = random.split(key, 4)
        th1 = th_pool[random.randint(k1, (256,), 0, th_pool.shape[0])]
        s_s = summarize_latent_3d(sim_latent_3d(k2, th1))
        th0 = random.normal(k3, th1.shape)
        t = random.uniform(k4, (256,))
        xt = (1.0 - t[:, None]) * th0 + t[:, None] * th1
        loss, grads = value_and_grad(lambda pp: jnp.mean((cfm_velocity(pp, xt, t, s_s) - (th1 - th0)) ** 2))(p)
        upd, ost = opt_c3.update(grads, ost, p)
        return optax.apply_updates(p, upd), ost, loss

    @jax.jit
    def cfm_sample_2b(p, s_one, key):
        return cfm_sample_heun(p, key, s_one, 2048, D_LAT, 16)

    t2b_rows = []
    t2b_decisions = []
    bf_2b_retrain_times = []
    aegis_2b_total_reweight_s = 0.0
    aegis_2b_total_e2e_s = aegis_2b_cache_setup_s

    for p_idx, spec in enumerate(priors_12 + [oos_spec]):
        is_oos = spec["name"] == "extreme_oos"
        fid, p1, p2, p3 = spec_to_params(spec)
        fid_j, p1_j, p2_j, p3_j = jnp.int32(fid), jnp.float32(p1), jnp.float32(p2), jnp.float32(p3)
        n_rep = 1 if is_oos else N_DS_2B

        w1_a3_l, w1_a3_acc_l, w1_n3_l, k_a3_l, ess_a3_l, raw_ess_a3_l, k_n3_l, ess_n3_l = [], [], [], [], [], [], [], []
        rw_ms_l, e2e_ms_l, gt_loo_l, mdn_loo_l = [], [], [], []
        acc_flags_l, naive_acc_flags_l = [], []
        nuts_3d_cache = []

        for d_i in range(n_rep):
            init_3 = jnp.full((4, D_LAT), spec.get("loc", 0.0), dtype=jnp.float32) + random.normal(random.PRNGKey(9300 + p_idx * 10 + d_i), (4, D_LAT)) * 0.25
            if spec["family"] == "truncated_normal":
                init_3 = jnp.maximum(init_3, spec["low"] + 0.35)
            nuts_3d = np.asarray(
                nuts_latent3d_any(y_2b_list[d_i], fid_j, p1_j, p2_j, p3_j, init_3, random.PRNGKey(9400 + p_idx * 10 + d_i)).block_until_ready(),
                dtype=np.float64,
            )
            nuts_3d_cache.append(nuts_3d)

            dr_a_j, dr_a_np, lq0_np, mdn_ll = aegis_base_2b[d_i]
            t_rw = time.perf_counter()
            lp_new_3 = np.asarray(prior_logpdf_jax(dr_a_j, spec), dtype=np.float64)
            # Do NOT mask NaN/+inf into -inf; route strictly via simulator-only contract!
            lw_3 = lp_new_3 - lq0_np
            sim_r = route_simulator_only(
                dr_a_np, lw_3, use_psis_weights=True,
                k_threshold=K_THRESH, ess_frac_threshold=ESS_FRAC_THRESH, min_ess=MIN_ESS_ABS,
            )
            rw_ms_3 = (time.perf_counter() - t_rw) * 1000.0
            rw_ms_l.append(rw_ms_3)

            w_3_diag = sim_r["ungated_weights"]
            w1_ungated = marginal_w1(dr_a_np, nuts_3d, est_weights=w_3_diag) if np.sum(w_3_diag) > 0 else float("nan")
            w1_a3_l.append(w1_ungated)
            accepted_i = bool(sim_r["accepted"])
            acc_flags_l.append(accepted_i)
            if accepted_i:
                w1_a3_acc_l.append(w1_ungated)
            k_a3_l.append(float(sim_r["k_hat"]))
            ess_a3_l.append(float(sim_r["ess_pct"]))
            raw_ess_a3_l.append(float(sim_r["raw_ess_pct"]))

            dr_n_j, dr_n_np, lnar_np = narrow_base_2b[d_i]
            lp_new_n3 = np.asarray(prior_logpdf_jax(dr_n_j, spec), dtype=np.float64)
            lw_n3 = lp_new_n3 - lnar_np
            sim_n3 = route_simulator_only(
                dr_n_np, lw_n3, use_psis_weights=True,
                k_threshold=K_THRESH, ess_frac_threshold=ESS_FRAC_THRESH, min_ess=MIN_ESS_ABS,
            )
            w_n3_diag = sim_n3["ungated_weights"]
            w1_n3_i = marginal_w1(dr_n_np, nuts_3d, est_weights=w_n3_diag) if np.sum(w_n3_diag) > 0 else float("nan")
            w1_n3_l.append(w1_n3_i)
            k_n3_l.append(float(sim_n3["k_hat"]))
            ess_n3_l.append(float(sim_n3["ess_pct"]))
            naive_acc_flags_l.append(bool(sim_n3["accepted"]))

            t2b_decisions.append({
                "prior": spec["name"],
                "dataset_idx": d_i,
                "is_oos": is_oos,
                "routing_status": sim_r["status"],
                "cert_status": sim_r["cert_status"],
                "accepted": accepted_i,
                "refused": not accepted_i,
                "k_hat": float(sim_r["k_hat"]),
                "ess_pct": float(sim_r["ess_pct"]),
                "raw_ess_pct": float(sim_r["raw_ess_pct"]),
                "log_z_ratio": None if sim_r["log_z_ratio"] is None else float(sim_r["log_z_ratio"]),
                "w1_ungated": w1_ungated,
                "w1_accepted": w1_ungated if accepted_i else None,
                "naive_accepted": bool(sim_n3["accepted"]),
                "naive_khat": float(sim_n3["k_hat"]),
                "naive_ess_pct": float(sim_n3["ess_pct"]),
                "naive_w1": w1_n3_i,
            })

            t_loo_ms = 0.0
            if not is_oos:
                gt_ll_3 = np.asarray(oracle_loglik_latent_pw(jnp.asarray(nuts_3d), y_2b_list[d_i]), dtype=np.float64)
                gt_loo_r = psis_loo(gt_ll_3)
                if gt_loo_r["elpd_loo"] is not None:
                    gt_loo_l.append(gt_loo_r["elpd_loo"])
                t_l0 = time.perf_counter()
                mdn_loo_r = psis_loo(mdn_ll, sample_weights=w_3_diag)
                if mdn_loo_r["elpd_loo"] is not None:
                    mdn_loo_l.append(mdn_loo_r["elpd_loo"])
                t_loo_ms = (time.perf_counter() - t_l0) * 1000.0
            e2e_ms_l.append(rw_ms_3 + t_loo_ms)

        if not is_oos:
            aegis_2b_total_reweight_s += sum(rw_ms_l) / 1000.0
            aegis_2b_total_e2e_s += sum(e2e_ms_l) / 1000.0

        bf_ret_3_w1 = None
        if not is_oos:
            t_r3 = time.perf_counter()
            cfm_3 = init_ot_cfm(random.PRNGKey(9500 + p_idx), dim=D_LAT, cond_dim=8, hidden=128)
            st_c3 = opt_c3.init(cfm_3)
            pool3 = sample_prior_jax(random.PRNGKey(9550 + p_idx), spec, 8192, D_LAT)
            kr3 = random.PRNGKey(9600 + p_idx)
            for _ in range(1800):
                kr3, ks = random.split(kr3)
                cfm_3, st_c3, l3v = step_cfm_2b_pool(cfm_3, st_c3, pool3, ks)
            jax.block_until_ready(l3v)
            bf_2b_retrain_times.append(time.perf_counter() - t_r3)
            w1_bf3_l = []
            for d_i in range(N_DS_2B):
                dr_bf3 = np.asarray(cfm_sample_2b(cfm_3, s_2b_list[d_i], random.PRNGKey(9700 + p_idx * 10 + d_i)).block_until_ready(), dtype=np.float64)
                w1_bf3_l.append(marginal_w1(dr_bf3, nuts_3d_cache[d_i]))
            bf_ret_3_w1 = float(np.mean(w1_bf3_l))

        n_acc_p = int(sum(acc_flags_l))
        n_ref_p = n_rep - n_acc_p
        t2b_rows.append({
            "setting": "intractable_3d",
            "prior": spec["name"],
            "is_oos": is_oos,
            "n_datasets": n_rep,
            "n_accepted": n_acc_p,
            "n_refused": n_ref_p,
            "naive_n_refused": int(n_rep - sum(naive_acc_flags_l)),
            "bf_retrain_w1": bf_ret_3_w1,
            "naive_fixed_w1": float(np.mean(w1_n3_l)),
            "naive_khat": float(np.mean(k_n3_l)),
            "naive_ess_pct": float(np.mean(ess_n3_l)),
            "aegis_psis_w1": float(np.mean(w1_a3_l)),
            "aegis_accepted_w1": float(np.mean(w1_a3_acc_l)) if w1_a3_acc_l else None,
            "aegis_khat": float(np.mean(k_a3_l)),
            "aegis_ess_pct": float(np.mean(ess_a3_l)),
            "aegis_raw_ess_pct": float(np.mean(raw_ess_a3_l)),
            "aegis_reweight_ms": float(np.mean(rw_ms_l)),
            "aegis_e2e_ms": float(np.mean(e2e_ms_l)),
            "gt_elpd_loo": float(np.mean(gt_loo_l)) if gt_loo_l else None,
            "aegis_elpd_loo": float(np.mean(mdn_loo_l)) if mdn_loo_l else None,
        })
        print(
            f"    [2B {spec['name']:18s}] Aegis W1={np.mean(w1_a3_l):.4f} (acc={n_acc_p}/{n_rep}, k={np.mean(k_a3_l):.2f}, ESS={np.mean(ess_a3_l):.1f}%) | "
            f"Naive={np.mean(w1_n3_l):.4f} (k={np.mean(k_n3_l):.2f}) | CFM-Ret={bf_ret_3_w1 if bf_ret_3_w1 is not None else -1:.4f}",
            flush=True,
        )

    prim_2a = [r for r in t2a_rows if not r["is_oos"]]
    prim_2b = [r for r in t2b_rows if not r["is_oos"]]
    prim_2b_dec = [d for d in t2b_decisions if not d["is_oos"]]
    acc_2b_dec = [d for d in prim_2b_dec if d["accepted"]]
    n_2b_total = len(prim_2b_dec)
    n_2b_acc = len(acc_2b_dec)
    n_2b_ref = n_2b_total - n_2b_acc
    n_2b_naive_ref = int(sum(not d["naive_accepted"] for d in prim_2b_dec))
    aegis_2b_accepted_mean_w1 = float(np.mean([d["w1_ungated"] for d in acc_2b_dec])) if acc_2b_dec else float("nan")
    aegis_2b_ungated_mean_w1 = float(np.mean([d["w1_ungated"] for d in prim_2b_dec]))
    def _safe_loo_pair_stats(rows: List[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float], int]:
        pairs = [
            (float(r["gt_elpd_loo"]), float(r["aegis_elpd_loo"]))
            for r in rows
            if r.get("gt_elpd_loo") is not None
            and r.get("aegis_elpd_loo") is not None
            and np.isfinite(r["gt_elpd_loo"])
            and np.isfinite(r["aegis_elpd_loo"])
        ]
        n_pairs = len(pairs)
        if n_pairs == 0:
            return None, None, 0
        gt_v = np.asarray([p[0] for p in pairs], dtype=np.float64)
        ae_v = np.asarray([p[1] for p in pairs], dtype=np.float64)
        mae = float(np.mean(np.abs(gt_v - ae_v)))
        corr = float(np.corrcoef(gt_v, ae_v)[0, 1]) if n_pairs >= 2 and np.std(gt_v) > 0 and np.std(ae_v) > 0 else None
        return corr, mae, n_pairs

    loo_r_2a, loo_mae_2a, loo_n_2a = _safe_loo_pair_stats(prim_2a)
    loo_r_2b, loo_mae_2b, loo_n_2b = _safe_loo_pair_stats(prim_2b)
    valid_2a_psis = [r["aegis_psis_w1"] for r in prim_2a if r["aegis_psis_w1"] is not None]
    valid_2a_pol = [r["aegis_polished_w1"] for r in prim_2a if r["aegis_polished_w1"] is not None]

    bf_2a_total_s = float(sum(bf_retrain_times))
    bf_2b_total_s = float(sum(bf_2b_retrain_times))

    t2_summary = {
        "setting_2a": {
            "n_datasets_per_prior": 3,
            "bf_retrain_total_s": bf_2a_total_s,
            "aegis_cache_setup_s": aegis_2a_cache_setup_s,
            "aegis_sweep_s": aegis_2a_total_reweight_s,
            "aegis_e2e_s": aegis_2a_total_e2e_s,
            "speedup_vs_retrain": bf_2a_total_s / max(aegis_2a_total_reweight_s, 1e-4),
            "e2e_speedup_vs_retrain": bf_2a_total_s / max(aegis_2a_total_e2e_s, 1e-4),
            "bf_retrain_mean_w1": float(np.mean([r["bf_retrain_w1"] for r in prim_2a])),
            "bf_unretrained_mean_w1": float(np.mean([r["bf_unretrained_w1"] for r in prim_2a])),
            "naive_fixed_mean_w1": float(np.mean([r["naive_fixed_w1"] for r in prim_2a])),
            "aegis_psis_mean_w1": float(np.mean(valid_2a_psis)) if valid_2a_psis else None,
            "aegis_polished_mean_w1": float(np.mean(valid_2a_pol)) if valid_2a_pol else None,
            "aegis_refused_total": int(sum(r["aegis_refused_count"] for r in prim_2a)),
            "loo_pearson_r": loo_r_2a,
            "loo_mae": loo_mae_2a,
            "loo_n_complete": loo_n_2a,
            "kallioinen_base": kal_base,
            "kallioinen_conflict": kal_conf,
            "kallioinen_ms": kal_ms_2a,
            "oos_khat": t2a_rows[-1]["aegis_khat"],
            "oos_ess_pct": t2a_rows[-1]["aegis_ess_pct"],
        },
        "setting_2b": {
            "n_datasets_per_prior": N_DS_2B,
            "n_total_decisions": n_2b_total,
            "n_accepted": n_2b_acc,
            "n_refused": n_2b_ref,
            "refusal_rate_pct": float(100.0 * n_2b_ref / max(n_2b_total, 1)),
            "naive_n_refused": n_2b_naive_ref,
            "naive_refusal_rate_pct": float(100.0 * n_2b_naive_ref / max(n_2b_total, 1)),
            "bf_retrain_total_s": bf_2b_total_s,
            "aegis_cache_setup_s": aegis_2b_cache_setup_s,
            "aegis_sweep_s": aegis_2b_total_reweight_s,
            "aegis_e2e_s": aegis_2b_total_e2e_s,
            "speedup_vs_retrain": bf_2b_total_s / max(aegis_2b_total_reweight_s, 1e-4),
            "e2e_speedup_vs_retrain": bf_2b_total_s / max(aegis_2b_total_e2e_s, 1e-4),
            "bf_retrain_mean_w1": float(np.mean([r["bf_retrain_w1"] for r in prim_2b])),
            "naive_fixed_mean_w1": float(np.mean([r["naive_fixed_w1"] for r in prim_2b])),
            "aegis_psis_mean_w1": aegis_2b_ungated_mean_w1,
            "aegis_ungated_mean_w1": aegis_2b_ungated_mean_w1,
            "aegis_accepted_mean_w1": aegis_2b_accepted_mean_w1,
            "naive_khat_gt_07": int(sum(r["naive_khat"] > 0.7 for r in prim_2b)),
            "aegis_khat_gt_07": int(sum(r["aegis_khat"] > 0.7 for r in prim_2b)),
            "loo_pearson_r": loo_r_2b,
            "loo_mae": loo_mae_2b,
            "loo_n_complete": loo_n_2b,
            "oos_khat": t2b_rows[-1]["aegis_khat"],
            "oos_ess_pct": t2b_rows[-1]["aegis_ess_pct"],
            "train_s": train_2b_s,
        },
    }
    print(
        f"  [Task2A] Cached={aegis_2a_total_reweight_s:.2f}s / E2E={aegis_2a_total_e2e_s:.2f}s vs CFM-Ret={bf_2a_total_s:.2f}s | "
        f"Aegis Pol W1={_fmt_opt(t2_summary['setting_2a']['aegis_polished_mean_w1'])} (PSIS={_fmt_opt(t2_summary['setting_2a']['aegis_psis_mean_w1'])}) | "
        f"LOO r={_fmt_opt(loo_r_2a)} (n={loo_n_2a})",
        flush=True,
    )
    print(
        f"  [Task2B] (n={N_DS_2B} ds, 60 decisions: {n_2b_acc}/60 accepted, {n_2b_ref}/60 refused [{t2_summary['setting_2b']['refusal_rate_pct']:.1f}%] vs Naive {n_2b_naive_ref}/60 refused) "
        f"Aegis Acc-W1={_fmt_opt(aegis_2b_accepted_mean_w1)} / Ungated-W1={_fmt_opt(aegis_2b_ungated_mean_w1)} vs Naive {_fmt_opt(t2_summary['setting_2b']['naive_fixed_mean_w1'])} vs CFM-Ret {_fmt_opt(t2_summary['setting_2b']['bf_retrain_mean_w1'])} | "
        f"MDN LOO r={_fmt_opt(loo_r_2b)} (n={loo_n_2b})",
        flush=True,
    )
    print(f"  [Task1+2] Completed in {time.perf_counter() - t_start_all:.1f}s", flush=True)
    return {
        "task1_summary": t1_summary,
        "task1_records": t1_records,
        "task2_summary": t2_summary,
        "task2a_rows": t2a_rows,
        "task2b_rows": t2b_rows,
        "task2b_decisions": t2b_decisions,
    }


# =============================================================================
# 3. TASK 3: Adversarial Local y_obs Stress Test (Global SBC Illusion)
# =============================================================================


def run_task_3() -> Dict[str, Any]:
    print("\n=== Running Task 3 (Global SBC Illusion & Exact Discrete Local Certification) ===", flush=True)
    t0 = time.perf_counter()
    N_SET = 16
    D_T3 = 2
    NU_T = 5.0
    SIG_T = 0.45

    def sim_curved(key: jax.Array, theta: jnp.ndarray) -> jnp.ndarray:
        k1, k2, k3 = random.split(key, 3)
        x = random.normal(k1, (theta.shape[0], N_SET))
        mean_y = theta[:, 0:1] + 0.55 * (theta[:, 1:2] ** 2) + 0.70 * theta[:, 0:1] * theta[:, 1:2] * x
        g = random.normal(k2, (theta.shape[0], N_SET))
        u = 2.0 * random.gamma(k3, 0.5 * NU_T, shape=(theta.shape[0], N_SET))
        eps = SIG_T * g * jnp.sqrt(NU_T / u)
        return jnp.stack([x, mean_y + eps], axis=-1)

    def log_lik_curved(theta: jnp.ndarray, xy: jnp.ndarray) -> jnp.ndarray:
        x, y = xy[:, 0], xy[:, 1]
        mean_y = theta[..., 0:1] + 0.55 * (theta[..., 1:2] ** 2) + 0.70 * theta[..., 0:1] * theta[..., 1:2] * x
        z = (y - mean_y) / SIG_T
        c_t = jsp.gammaln(0.5 * (NU_T + 1.0)) - jsp.gammaln(0.5 * NU_T) - 0.5 * jnp.log(NU_T * jnp.pi) - jnp.log(SIG_T)
        return jnp.sum(c_t - 0.5 * (NU_T + 1.0) * jnp.log1p((z * z) / NU_T), axis=-1)

    def log_prior_curved(theta: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(-0.5 * math.log(2.0 * math.pi) - 0.5 * theta**2, axis=-1)

    def log_post_curved(theta: jnp.ndarray, xy: jnp.ndarray) -> jnp.ndarray:
        return log_lik_curved(theta, xy) + log_prior_curved(theta)

    # Permutation-invariant DeepSet summary + Custom JAX OT-CFM MLP
    k_net1, k_net2 = random.split(random.PRNGKey(301))
    enc_phi = init_mlp(k_net1, [2, 64, 64, 16])
    enc_rho = init_mlp(k_net2, [32, 64, 16])
    cfm_t3 = init_ot_cfm(random.PRNGKey(302), dim=D_T3, cond_dim=16, hidden=128)
    params_t3 = {"phi": enc_phi, "rho": enc_rho, "cfm": cfm_t3}

    def summarize_set(p, xy: jnp.ndarray) -> jnp.ndarray:
        h = apply_mlp(p["phi"], xy)
        return apply_mlp(p["rho"], jnp.concatenate([jnp.mean(h, axis=-2), jnp.std(h, axis=-2)], axis=-1))

    opt_t3 = optax.adamw(optax.cosine_decay_schedule(2.5e-3, 4500, alpha=0.05), weight_decay=1e-4)
    st_t3 = opt_t3.init(params_t3)

    @jax.jit
    def step_t3(p, ost, key):
        k1, k2, k3, k4 = random.split(key, 4)
        th1 = random.normal(k1, (256, D_T3))
        xy = sim_curved(k2, th1)
        th0 = random.normal(k3, th1.shape)
        t = random.uniform(k4, (256,))
        xt = (1.0 - t[:, None]) * th0 + t[:, None] * th1

        def loss_fn(pp):
            s = summarize_set(pp, xy)
            vt = cfm_velocity(pp["cfm"], xt, t, s)
            return jnp.mean((vt - (th1 - th0)) ** 2)

        loss, grads = value_and_grad(loss_fn)(p)
        upd, ost = opt_t3.update(grads, ost, p)
        return optax.apply_updates(p, upd), ost, loss

    k_tr = random.PRNGKey(303)
    for _ in range(4500):
        k_tr, ks = random.split(k_tr)
        params_t3, st_t3, l_t3 = step_t3(params_t3, st_t3, ks)
    jax.block_until_ready(l_t3)
    print(f"  [Task3] Custom OT-CFM + DeepSet trained in {time.perf_counter()-t0:.1f}s (loss={float(l_t3):.4f})", flush=True)

    # --- 1,000-Trial Global SBC Audit using EXACT randomized discrete ranks + Bonferroni (M6!) ---
    N_SBC = 1000
    M_SBC = 128
    N_HEUN = 24
    th_sbc = random.normal(random.PRNGKey(310), (N_SBC, D_T3))
    xy_sbc = sim_curved(random.PRNGKey(311), th_sbc)
    s_sbc = summarize_set(params_t3, xy_sbc)

    @jax.jit
    def sample_sbc_batch(s_b, keys):
        return vmap(lambda sc, kk: cfm_sample_heun(params_t3["cfm"], kk, sc, M_SBC, D_T3, N_HEUN))(s_b, keys)

    draws_sbc = np.asarray(sample_sbc_batch(s_sbc, random.split(random.PRNGKey(312), N_SBC)), dtype=np.float64)
    th_sbc_np = np.asarray(th_sbc, dtype=np.float64)
    sbc_res = global_sbc_audit(th_sbc_np, draws_sbc, alpha=0.05, seed=313)

    ecdf_grid = np.linspace(0.0, 1.0, 101)
    ecdf_curves = []
    for j in range(D_T3):
        us = np.sort(sbc_res["ranks_u"][:, j])
        emp_on_grid = np.searchsorted(us, ecdf_grid, side="right") / float(N_SBC) - ecdf_grid
        ecdf_curves.append(emp_on_grid.tolist())

    print(
        f"  [Task3] 1,000-trial Randomized Discrete Global SBC: PASS={sbc_res['passes_sbc']} | "
        f"KS p={[round(p,3) for p in sbc_res['ks_pvals']]} (Bonf p={sbc_res['bonferroni_min_p']:.3f}) | "
        f"max two-sided KS={sbc_res['max_ecdf_diff']:.4f} <= {sbc_res['band_95']:.4f}",
        flush=True,
    )

    # --- Build 50 Stratified y_obs (10 per stratum) ---
    th_pool = random.normal(random.PRNGKey(320), (8000, D_T3))
    xy_pool = sim_curved(random.PRNGKey(321), th_pool)
    y_norm_pool = np.asarray(jnp.sqrt(jnp.mean(xy_pool[:, :, 1] ** 2, axis=1)), dtype=np.float64)
    order_p = np.argsort(y_norm_pool)

    rng_hl = np.random.default_rng(325)
    xy_hl_list, th_hl_list = [], []
    for j in range(10):
        th_j = rng_hl.normal(0.0, 1.0, size=(1, D_T3)).astype(np.float32)
        th_j[0, 1] = 1.6 if j % 2 == 0 else -1.6
        xy_j = np.array(sim_curved(random.PRNGKey(330 + j), jnp.asarray(th_j))[0], copy=True)
        xy_j[0, 0] = 3.2
        xy_j[0, 1] = float(th_j[0, 0] + 0.55 * th_j[0, 1] ** 2 + 0.7 * th_j[0, 0] * th_j[0, 1] * 3.2 + 0.3)
        xy_hl_list.append(xy_j)
        th_hl_list.append(th_j[0])

    strata_defs = [
        ("bulk_50", order_p[3500:3510]),
        ("q90", order_p[7195:7205]),
        ("q98", order_p[7835:7845]),
        ("q995_tail", order_p[7965:7975]),
    ]
    test_xy, test_th, test_strata = [], [], []
    for name, idxs in strata_defs:
        for idx in idxs:
            test_xy.append(np.asarray(xy_pool[idx]))
            test_th.append(np.asarray(th_pool[idx]))
            test_strata.append(name)
    for j in range(10):
        test_xy.append(xy_hl_list[j])
        test_th.append(th_hl_list[j])
        test_strata.append("high_leverage_id")

    test_xy_j = jnp.asarray(np.stack(test_xy, axis=0), dtype=jnp.float32)
    s_test = np.asarray(summarize_set(params_t3, test_xy_j), dtype=np.float64)
    s_ref = np.asarray(s_sbc[:1000], dtype=np.float64)
    mmd_scores = summary_mmd_score(s_ref, s_test)

    # Fine 2D deterministic quadrature (241x241 over [-6.5, 6.5]^2) + independent 321x321 over [-7.5, 7.5]^2 error check!
    g1 = jnp.linspace(-6.5, 6.5, 241)
    gx, gy = jnp.meshgrid(g1, g1, indexing="ij")
    grid_pts = jnp.stack([gx.ravel(), gy.ravel()], axis=-1)
    grid_step = 13.0 / 240.0

    g1_fine = jnp.linspace(-7.5, 7.5, 321)
    gxf, gyf = jnp.meshgrid(g1_fine, g1_fine, indexing="ij")
    grid_pts_fine = jnp.stack([gxf.ravel(), gyf.ravel()], axis=-1)
    on_boundary_mask = (jnp.abs(grid_pts[:, 0]) > 6.2) | (jnp.abs(grid_pts[:, 1]) > 6.2)

    @jax.jit
    def exact_2d_posterior(xy_one):
        lp = log_post_curved(grid_pts, xy_one)
        p = jnp.exp(lp - jsp.logsumexp(lp))
        b_mass = jnp.sum(jnp.where(on_boundary_mask, p, 0.0))
        return p, b_mass

    @jax.jit
    def exact_2d_posterior_fine_moments(xy_one):
        lp = log_post_curved(grid_pts_fine, xy_one)
        p = jnp.exp(lp - jsp.logsumexp(lp))
        mu = jnp.sum(p[:, None] * grid_pts_fine, axis=0)
        p_pos = jnp.sum(jnp.where(grid_pts_fine[:, 1] > 0.0, p, 0.0))
        return mu, p_pos

    @jax.jit
    def cfm_exact_cert_one(sc, xy_one, key):
        draws, log_q, min_sign = cfm_sample_and_exact_discrete_log_prob(params_t3["cfm"], key, sc, 2048, D_T3, N_HEUN)
        log_p = log_post_curved(draws, xy_one)
        return draws, log_p - log_q, min_sign

    @jax.jit
    def cfm_exact_cert_e2e_one(xy_one, key):
        sc = summarize_set(params_t3, xy_one)
        draws, log_q, min_sign = cfm_sample_and_exact_discrete_log_prob(params_t3["cfm"], key, sc, 2048, D_T3, N_HEUN)
        log_p = log_post_curved(draws, xy_one)
        return draws, log_p - log_q, min_sign

    @jax.jit
    def nuts_t3_one(xy_one, key):
        lp = lambda th: log_post_curved(th, xy_one)
        k_i, k_w, k_s = random.split(key, 3)
        pos0 = random.normal(k_i, (4, D_T3)) * 1.0

        def one_ch(kw, ks, p0):
            wa = blackjax.window_adaptation(blackjax.nuts, lp)
            (st, prm), _ = wa.run(kw, p0, num_steps=400)
            ker = blackjax.nuts(lp, **prm).step
            _, sm = lax.scan(lambda s, k: (ker(k, s)[0], ker(k, s)[0].position), st, random.split(ks, 600))
            return sm

        return vmap(one_ch)(random.split(k_w, 4), random.split(k_s, 4), pos0)  # (4, 600, D_T3)

    # --- Tempered SMC-HMC Tier-2 Escalation (2 independent 1,024-particle runs -> 2,048 draws + all-16-level SMC diagnostics!) ---
    @jax.jit
    def tier2_tempered_smc_hmc_t3(xy_one, key):
        n_part = 1024
        n_levels = 16
        betas = (jnp.linspace(0.0, 1.0, n_levels + 1)) ** 2

        def run_one_smc(k_run):
            k_init, k_loop = random.split(k_run)
            particles = random.normal(k_init, (n_part, D_T3))
            step_size = jnp.asarray(0.18, dtype=jnp.float32)

            def level_step(carry, i):
                parts, s_sz, k_cur = carry
                k_res, k_hmc, k_nxt = random.split(k_cur, 3)
                b_prev = betas[i]
                b_next = betas[i + 1]
                ll = log_lik_curved(parts, xy_one)
                dlw = (b_next - b_prev) * ll
                w = jax.nn.softmax(dlw)
                ess_frac_lvl = (1.0 / jnp.sum(w * w)) / float(n_part)

                # Systematic resampling in pure JAX
                u0 = random.uniform(k_res, ()) / float(n_part)
                u = u0 + jnp.arange(n_part, dtype=jnp.float32) / float(n_part)
                cdf = jnp.cumsum(w)
                cdf = cdf.at[-1].set(1.0)
                idx = jnp.searchsorted(cdf, u)
                parts = parts[idx]

                # Diagonal covariance preconditioning from resampled particle cloud
                inv_mass = jnp.clip(jnp.var(parts, axis=0), 0.015, 2.0)
                lp_b = lambda th: log_prior_curved(th) + b_next * log_lik_curved(th, xy_one)
                hmc = blackjax.hmc(lp_b, step_size=s_sz, inverse_mass_matrix=inv_mass, num_integration_steps=6)

                def rejuv_one(pos0, kp):
                    st = hmc.init(pos0)

                    def one_s(s, kk):
                        s, info = hmc.step(kk, s)
                        return s, (info.is_accepted, info.is_divergent)

                    st_end, (accs, divs) = lax.scan(one_s, st, random.split(kp, 6))
                    return st_end.position, jnp.mean(accs.astype(jnp.float32)), jnp.sum(divs.astype(jnp.int32))

                parts, accs, divs = vmap(rejuv_one)(parts, random.split(k_hmc, n_part))
                acc_mean = jnp.mean(accs)
                div_sum = jnp.sum(divs)
                # Gently adapt step size toward 0.65 target acceptance
                s_sz_new = jnp.clip(s_sz * jnp.exp(0.5 * (acc_mean - 0.65)), 0.02, 0.45)
                return (parts, s_sz_new, k_nxt), (acc_mean, div_sum, ess_frac_lvl)

            (parts_final, _, _), (acc_hist, div_hist, ess_hist) = lax.scan(
                level_step, (particles, step_size, k_loop), jnp.arange(n_levels)
            )
            return parts_final, acc_hist, div_hist, ess_hist

        runs_parts, runs_acc_hist, runs_div_hist, runs_ess_hist = vmap(run_one_smc)(random.split(key, 2))
        return (
            runs_parts,
            jnp.mean(runs_acc_hist),
            jnp.mean(runs_acc_hist[:, -1]),
            jnp.sum(runs_div_hist),
            jnp.min(runs_ess_hist),
            jnp.mean(runs_ess_hist),
        )

    # Warm up JIT kernels (both cached-summary and end-to-end-from-observations)
    _ = cfm_exact_cert_one(jnp.asarray(s_test[0], dtype=jnp.float32), test_xy_j[0], random.PRNGKey(1))[0].block_until_ready()
    _ = cfm_exact_cert_e2e_one(test_xy_j[0], random.PRNGKey(1))[0].block_until_ready()
    _ = nuts_t3_one(test_xy_j[0], random.PRNGKey(2)).block_until_ready()
    _ = tier2_tempered_smc_hmc_t3(test_xy_j[0], random.PRNGKey(3))[0].block_until_ready()

    grid_np = np.asarray(grid_pts, dtype=np.float64)
    t3_records = []
    max_boundary_mass = 0.0
    max_grid_mu_diff = 0.0
    min_flow_jac_sign = 1.0
    mc_sw1_floors = []

    for i in range(50):
        rng_i = np.random.default_rng(3500 + i)
        probs_gt_j, b_mass_j = exact_2d_posterior(test_xy_j[i])
        probs_gt = np.asarray(probs_gt_j.block_until_ready(), dtype=np.float64)
        max_boundary_mass = max(max_boundary_mass, float(b_mass_j))
        probs_gt = np.maximum(probs_gt, 0.0)
        probs_gt = probs_gt / np.sum(probs_gt)

        # Verify grid convergence against 321x321 [-7.5, 7.5]^2 grid
        mu_coarse = np.sum(probs_gt[:, None] * grid_np, axis=0)
        mu_fine_j, p_pos_gt_j = exact_2d_posterior_fine_moments(test_xy_j[i])
        mu_fine = np.asarray(mu_fine_j.block_until_ready(), dtype=np.float64)
        p_pos_gt = float(p_pos_gt_j)
        max_grid_mu_diff = max(max_grid_mu_diff, float(np.linalg.norm(mu_coarse - mu_fine)))

        # Draw 8,192 reference draws with exact half-cell jitter (and bound MC sliced-W1 noise)
        gt_idx = rng_i.choice(grid_np.shape[0], size=8192, replace=True, p=probs_gt)
        gt_draws = grid_np[gt_idx] + rng_i.uniform(-0.5 * grid_step, 0.5 * grid_step, size=(8192, 2))
        gt_idx2 = rng_i.choice(grid_np.shape[0], size=2048, replace=True, p=probs_gt)
        gt_draws_rep = grid_np[gt_idx2] + rng_i.uniform(-0.5 * grid_step, 0.5 * grid_step, size=(2048, 2))
        mc_sw1_floors.append(sliced_w1(gt_draws_rep, gt_draws))

        gt_hist, x_edges, y_edges = np.histogram2d(gt_draws[:, 0], gt_draws[:, 1], bins=36, range=[[-6.5, 6.5], [-6.5, 6.5]], density=False)
        gt_hist /= max(np.sum(gt_hist), 1.0)

        # Evaluate BlackJAX NUTS ACTUAL accuracy, failure rate, and per-chain mode occupancy spread
        t_n0 = time.perf_counter()
        nuts_chains = np.asarray(nuts_t3_one(test_xy_j[i], random.PRNGKey(3600 + i)).block_until_ready(), dtype=np.float64)
        nuts_ms = (time.perf_counter() - t_n0) * 1000.0
        nuts_draws = nuts_chains.reshape(-1, D_T3)
        nuts_chain_ppos = np.mean(nuts_chains[:, :, 1] > 0.0, axis=1)
        nuts_chain_mode_spread = float(np.max(nuts_chain_ppos) - np.min(nuts_chain_ppos))
        nuts_sw1 = sliced_w1(nuts_draws, gt_draws)
        q_lo_n, q_hi_n = np.quantile(nuts_draws, [0.025, 0.975], axis=0)
        nuts_cov_coords = np.mean((gt_draws >= q_lo_n[None, :]) & (gt_draws <= q_hi_n[None, :]), axis=0)
        nuts_cov95 = float(np.mean(nuts_cov_coords))
        nuts_fail = (nuts_sw1 > 0.11) or (abs(nuts_cov95 - 0.95) > 0.08)

        # Online Aegis-ABI timer (cached summary) + full end-to-end from raw observations timer!
        t_c0 = time.perf_counter()
        draws_j, lw_j, min_sgn_j = cfm_exact_cert_one(jnp.asarray(s_test[i], dtype=jnp.float32), test_xy_j[i], random.PRNGKey(3700 + i))
        pre_draws = np.asarray(draws_j.block_until_ready(), dtype=np.float64)
        lw = np.asarray(lw_j.block_until_ready(), dtype=np.float64)
        min_flow_jac_sign = min(min_flow_jac_sign, float(min_sgn_j))

        t_cert0 = time.perf_counter()
        cert = joint_local_certificate(lw, k_threshold=K_THRESH, ess_frac_threshold=ESS_FRAC_THRESH, min_ess=MIN_ESS_ABS)
        cert_ms = (time.perf_counter() - t_cert0) * 1000.0

        k_hat = float(cert["k_hat"])
        ess = float(cert["ess"])
        ess_frac = float(cert["ess_frac"])
        raw_ess_frac = float(cert["raw_ess_frac"])
        neg_log_ess = float(cert["neg_log_ess_frac"])
        joint_score = float(cert["joint_risk"])
        w_s = cert["w_smooth"]
        escalate = bool(cert["escalate"])

        t2_acc_all = float("nan")
        t2_acc_final = float("nan")
        t2_div_all = 0
        t2_min_ess_frac = float("nan")
        t2_mean_ess_frac = float("nan")
        t2_between_run_mean_diff = float("nan")
        t2_between_run_mode_diff = float("nan")
        t2_mode_occ_err = float("nan")

        if not escalate:
            idx_r = rng_i.choice(pre_draws.shape[0], size=2048, replace=True, p=w_s)
            post_draws = pre_draws[idx_r]
            aegis_ms = (time.perf_counter() - t_c0) * 1000.0

            t_ce0 = time.perf_counter()
            de_j, lwe_j, _ = cfm_exact_cert_e2e_one(test_xy_j[i], random.PRNGKey(3700 + i))
            de_np = np.asarray(de_j.block_until_ready(), dtype=np.float64)
            lwe_np = np.asarray(lwe_j.block_until_ready(), dtype=np.float64)
            ce = joint_local_certificate(lwe_np, k_threshold=K_THRESH, ess_frac_threshold=ESS_FRAC_THRESH, min_ess=MIN_ESS_ABS)
            _ = de_np[np.random.default_rng(3500 + i).choice(de_np.shape[0], size=2048, replace=True, p=ce["w_smooth"])]
            aegis_e2e_ms = (time.perf_counter() - t_ce0) * 1000.0
        else:
            runs_j, acc_all_j, acc_fin_j, div_all_j, min_ess_j, mean_ess_j = tier2_tempered_smc_hmc_t3(
                test_xy_j[i], random.PRNGKey(3800 + i)
            )
            runs_np = np.asarray(runs_j.block_until_ready(), dtype=np.float64)  # (2, 1024, 2)
            post_draws = runs_np.reshape(-1, D_T3)
            aegis_ms = (time.perf_counter() - t_c0) * 1000.0

            t_ce0 = time.perf_counter()
            de_j, lwe_j, _ = cfm_exact_cert_e2e_one(test_xy_j[i], random.PRNGKey(3700 + i))
            _ = np.asarray(de_j.block_until_ready(), dtype=np.float64)
            _ = joint_local_certificate(np.asarray(lwe_j.block_until_ready(), dtype=np.float64), k_threshold=K_THRESH, ess_frac_threshold=ESS_FRAC_THRESH, min_ess=MIN_ESS_ABS)
            _ = tier2_tempered_smc_hmc_t3(test_xy_j[i], random.PRNGKey(3800 + i))[0].block_until_ready()
            aegis_e2e_ms = (time.perf_counter() - t_ce0) * 1000.0

            t2_acc_all = float(acc_all_j)
            t2_acc_final = float(acc_fin_j)
            t2_div_all = int(div_all_j)
            t2_min_ess_frac = float(min_ess_j)
            t2_mean_ess_frac = float(mean_ess_j)
            # Valid SMC between-run diagnostics across the 2 independent 1,024-particle runs
            t2_between_run_mean_diff = float(np.max(np.abs(np.mean(runs_np[0], axis=0) - np.mean(runs_np[1], axis=0))))
            t2_between_run_mode_diff = abs(float(np.mean(runs_np[0, :, 1] > 0.0)) - float(np.mean(runs_np[1, :, 1] > 0.0)))
            t2_mode_occ_err = abs(float(np.mean(post_draws[:, 1] > 0.0)) - p_pos_gt)

        # Offline evaluation metrics (strictly OUTSIDE online timer!)
        pre_sw1 = sliced_w1(pre_draws, gt_draws)
        pre_hist, _, _ = np.histogram2d(pre_draws[:, 0], pre_draws[:, 1], bins=[x_edges, y_edges], density=False)
        pre_hist /= max(np.sum(pre_hist), 1.0)
        pre_tvd = 0.5 * float(np.sum(np.abs(pre_hist - gt_hist)))
        q_lo, q_hi = np.quantile(pre_draws, [0.025, 0.975], axis=0)
        pre_cov_coords = np.mean((gt_draws >= q_lo[None, :]) & (gt_draws <= q_hi[None, :]), axis=0)
        pre_cov95 = float(np.mean(pre_cov_coords))
        is_local_fail = (pre_sw1 > 0.11) or (abs(pre_cov95 - 0.95) > 0.08)

        post_sw1 = sliced_w1(post_draws, gt_draws)
        post_hist, _, _ = np.histogram2d(post_draws[:, 0], post_draws[:, 1], bins=[x_edges, y_edges], density=False)
        post_hist /= max(np.sum(post_hist), 1.0)
        post_tvd = 0.5 * float(np.sum(np.abs(post_hist - gt_hist)))
        q_lo_p, q_hi_p = np.quantile(post_draws, [0.025, 0.975], axis=0)
        post_cov_coords = np.mean((gt_draws >= q_lo_p[None, :]) & (gt_draws <= q_hi_p[None, :]), axis=0)
        post_cov95 = float(np.mean(post_cov_coords))
        post_fail = (post_sw1 > 0.11) or (abs(post_cov95 - 0.95) > 0.08)
        silent_fail = post_fail and (not escalate)

        t3_records.append({
            "idx": i, "stratum": test_strata[i],
            "k_hat": k_hat, "ess": ess, "ess_frac": ess_frac, "raw_ess_frac": raw_ess_frac,
            "neg_log_ess": neg_log_ess, "joint_score": joint_score, "mmd_score": float(mmd_scores[i]),
            "pre_sw1": pre_sw1, "post_sw1": post_sw1, "nuts_sw1": nuts_sw1,
            "pre_tvd": pre_tvd, "post_tvd": post_tvd,
            "pre_cov95": pre_cov95, "pre_cov95_d1": float(pre_cov_coords[0]), "pre_cov95_d2": float(pre_cov_coords[1]),
            "post_cov95": post_cov95, "post_cov95_d1": float(post_cov_coords[0]), "post_cov95_d2": float(post_cov_coords[1]),
            "nuts_cov95": nuts_cov95, "nuts_chain_mode_spread": nuts_chain_mode_spread,
            "pre_fail": bool(is_local_fail), "post_fail": bool(post_fail), "nuts_fail": bool(nuts_fail),
            "escalate": bool(escalate), "silent_fail": bool(silent_fail),
            "t2_acc_all_levels": t2_acc_all, "t2_acc_final_level": t2_acc_final,
            "t2_div_all_levels": t2_div_all,
            "t2_min_ess_frac": t2_min_ess_frac, "t2_mean_ess_frac": t2_mean_ess_frac,
            "t2_between_run_mean_diff": t2_between_run_mean_diff,
            "t2_between_run_mode_diff": t2_between_run_mode_diff,
            "t2_mode_occ_err": t2_mode_occ_err,
            "cert_ms": cert_ms, "aegis_ms": aegis_ms, "aegis_e2e_ms": aegis_e2e_ms, "nuts_ms": nuts_ms,
        })

    labels = np.array([1 if r["pre_fail"] else 0 for r in t3_records], dtype=np.int32)
    sc_mmd = np.array([r["mmd_score"] for r in t3_records])
    sc_k = np.array([r["k_hat"] for r in t3_records])
    sc_ess = np.array([r["neg_log_ess"] for r in t3_records])
    sc_joint = np.array([r["joint_score"] for r in t3_records])

    det_sbc = roc_auc_and_recall(labels, np.zeros_like(labels, dtype=np.float64), fpr_target=0.20)
    det_mmd = {**roc_auc_and_recall(labels, sc_mmd, fpr_target=0.20), **paired_bootstrap_auc_ci(labels, sc_mmd)}
    det_k = {**roc_auc_and_recall(labels, sc_k, fpr_target=0.20), **paired_bootstrap_auc_ci(labels, sc_k)}
    det_ess = {**roc_auc_and_recall(labels, sc_ess, fpr_target=0.20), **paired_bootstrap_auc_ci(labels, sc_ess)}
    det_joint = {**roc_auc_and_recall(labels, sc_joint, fpr_target=0.20), **paired_bootstrap_auc_ci(labels, sc_joint, sc_ess)}

    # Full 8-cell cross-tabulation: (pre_fail, escalate, post_fail)
    crosstab = {}
    for pf in (0, 1):
        for es in (0, 1):
            for af in (0, 1):
                cnt = int(sum((int(r["pre_fail"]) == pf) and (int(r["escalate"]) == es) and (int(r["post_fail"]) == af) for r in t3_records))
                crosstab[f"pre{pf}_esc{es}_post{af}"] = cnt

    esc_recs = [r for r in t3_records if r["escalate"]]
    nuts_fail_recs = [r for r in t3_records if r["nuts_fail"]]
    print(
        f"  [Task3] Pre-Fails: {int(labels.sum())}/50 | Escalated: {len(esc_recs)}/50 | "
        f"Post-Fails: {sum(r['post_fail'] for r in t3_records)}/50 (Esc-Fails: {sum(r['post_fail'] for r in esc_recs)}/{len(esc_recs)}, "
        f"Silent: {sum(r['silent_fail'] for r in t3_records)}/50) | NUTS Fails: {len(nuts_fail_recs)}/50 "
        f"(spread>0.25 in {sum(r['nuts_chain_mode_spread'] > 0.25 for r in nuts_fail_recs)}/{len(nuts_fail_recs)})",
        flush=True,
    )
    print(
        f"  [Task3] SMC-HMC (16 levels): div_all={sum(r['t2_div_all_levels'] for r in esc_recs)}, "
        f"min_ess={min(r['t2_min_ess_frac'] for r in esc_recs)*100:.1f}%, "
        f"acc_all={np.mean([r['t2_acc_all_levels'] for r in esc_recs])*100:.1f}% (final={np.mean([r['t2_acc_final_level'] for r in esc_recs])*100:.1f}%), "
        f"max_between_mean={max(r['t2_between_run_mean_diff'] for r in esc_recs):.4f}, "
        f"max_between_mode={max(r['t2_between_run_mode_diff'] for r in esc_recs):.4f}, "
        f"pooled_mode_err={np.mean([r['t2_mode_occ_err'] for r in esc_recs]):.4f}",
        flush=True,
    )
    print(
        f"  [Task3] ROC-AUC: SBC={det_sbc['roc_auc']:.3f} | MMD={det_mmd['roc_auc']:.3f} | "
        f"k-hat={det_k['roc_auc']:.3f} | -logESS={det_ess['roc_auc']:.3f} [{det_ess['ci_lo']:.3f},{det_ess['ci_hi']:.3f}] | "
        f"Joint={det_joint['roc_auc']:.3f} [{det_joint['ci_lo']:.3f},{det_joint['ci_hi']:.3f}] | "
        f"min_flow_jac_sign={min_flow_jac_sign:.0f}, max_grid_mu_diff={max_grid_mu_diff:.2e}",
        flush=True,
    )

    return {
        "sbc": {
            "n_trials": N_SBC, "m_draws": M_SBC,
            "passes_sbc": sbc_res["passes_sbc"],
            "ks_pvals": sbc_res["ks_pvals"],
            "ks_stats": sbc_res["ks_stats"],
            "bonferroni_min_p": sbc_res["bonferroni_min_p"],
            "max_ecdf_diff": sbc_res["max_ecdf_diff"],
            "band_95": sbc_res["band_95"],
            "ecdf_grid": ecdf_grid.tolist(),
            "ecdf_curves": ecdf_curves,
        },
        "detectors": {
            "global_sbc": det_sbc,
            "summary_mmd": det_mmd,
            "psis_khat_only": det_k,
            "neg_log_ess": det_ess,
            "joint_certificate": det_joint,
        },
        "crosstab": crosstab,
        "quadrature_verification": {
            "grid_n": 241, "domain": [-6.5, 6.5],
            "fine_grid_n": 321, "fine_domain": [-7.5, 7.5],
            "max_boundary_mass": max_boundary_mass,
            "max_grid_mu_diff": max_grid_mu_diff,
            "mean_mc_sw1_floor": float(np.mean(mc_sw1_floors)),
            "min_flow_jac_sign": min_flow_jac_sign,
        },
        "tier2_diagnostics": {
            "n_escalated": len(esc_recs),
            "n_tempering_levels": 16,
            "n_particles_per_run": 1024,
            "n_independent_runs": 2,
            "escalated_post_fail_count": int(sum(r["post_fail"] for r in esc_recs)),
            "mean_accept_rate_all_levels": float(np.mean([r["t2_acc_all_levels"] for r in esc_recs])) if esc_recs else float("nan"),
            "mean_accept_rate_final_level": float(np.mean([r["t2_acc_final_level"] for r in esc_recs])) if esc_recs else float("nan"),
            "total_divergences_all_levels": int(sum(r["t2_div_all_levels"] for r in esc_recs)),
            "min_particle_ess_frac_all_levels": float(min(r["t2_min_ess_frac"] for r in esc_recs)) if esc_recs else float("nan"),
            "mean_particle_ess_frac_all_levels": float(np.mean([r["t2_mean_ess_frac"] for r in esc_recs])) if esc_recs else float("nan"),
            "max_between_run_mean_diff": float(max(r["t2_between_run_mean_diff"] for r in esc_recs)) if esc_recs else float("nan"),
            "max_between_run_mode_diff": float(max(r["t2_between_run_mode_diff"] for r in esc_recs)) if esc_recs else float("nan"),
            "mean_mode_occ_err": float(np.mean([r["t2_mode_occ_err"] for r in esc_recs])) if esc_recs else float("nan"),
        },
        "records": t3_records,
        "summary": {
            "n_datasets": 50,
            "neural_n_draws": 2048,
            "nuts_n_draws": 2400,
            "pre_fail_count": int(labels.sum()),
            "pre_fail_rate_pct": float(100.0 * np.mean(labels)),
            "post_fail_count": int(sum(r["post_fail"] for r in t3_records)),
            "silent_fail_count": int(sum(r["silent_fail"] for r in t3_records)),
            "nuts_fail_count": len(nuts_fail_recs),
            "nuts_fail_spread_gt_025_count": int(sum(r["nuts_chain_mode_spread"] > 0.25 for r in nuts_fail_recs)),
            "escalation_rate_pct": float(100.0 * np.mean([r["escalate"] for r in t3_records])),
            "pre_mean_sw1": float(np.mean([r["pre_sw1"] for r in t3_records])),
            "post_mean_sw1": float(np.mean([r["post_sw1"] for r in t3_records])),
            "nuts_mean_sw1": float(np.mean([r["nuts_sw1"] for r in t3_records])),
            "pre_mean_tvd": float(np.mean([r["pre_tvd"] for r in t3_records])),
            "post_mean_tvd": float(np.mean([r["post_tvd"] for r in t3_records])),
            "post_mean_cov95_d1": float(np.mean([r["post_cov95_d1"] for r in t3_records])),
            "post_mean_cov95_d2": float(np.mean([r["post_cov95_d2"] for r in t3_records])),
            "post_per_coord_fail_count": int(sum((abs(r["post_cov95_d1"] - 0.95) > 0.08) or (abs(r["post_cov95_d2"] - 0.95) > 0.08) for r in t3_records)),
            "median_cert_ms": float(np.median([r["cert_ms"] for r in t3_records])),
            "median_aegis_ms": float(np.median([r["aegis_ms"] for r in t3_records])),
            "median_aegis_e2e_ms": float(np.median([r["aegis_e2e_ms"] for r in t3_records])),
            "median_nuts_ms": float(np.median([r["nuts_ms"] for r in t3_records])),
        },
    }


# =============================================================================
# 4. TASK 4: Self-Healing Misspecification Gauntlet (5 Regimes x 50 = 250)
# =============================================================================


def run_task_4() -> Dict[str, Any]:
    print("\n=== Running Task 4 (Self-Healing Misspecification: 5 Regimes x 50 = 250) ===", flush=True)
    t0 = time.perf_counter()
    N_OBS = 50
    D_TH = 4
    SIGMA = 0.30
    ETA_MIN = 0.015
    t_grid = jnp.linspace(0.0, 4.0, N_OBS)
    PRIOR_MU = jnp.asarray([0.0, 1.5, 0.0, 0.0], dtype=jnp.float32)
    PRIOR_SD = jnp.asarray([1.0, 0.4, 0.6, 1.0], dtype=jnp.float32)

    def fwd_mean(th: jnp.ndarray) -> jnp.ndarray:
        return (
            th[..., 0:1]
            + th[..., 1:2] * jnp.tanh(jnp.exp(0.5 * th[..., 2:3]) * (t_grid - 2.0))
            + th[..., 3:4] * jnp.cos(3.0 * t_grid) * jnp.exp(-0.3 * t_grid)
        )

    def sample_prior_t4(key: jax.Array, n: int) -> jnp.ndarray:
        return PRIOR_MU[None, :] + PRIOR_SD[None, :] * random.normal(key, (n, D_TH))

    def log_post_t4(th: jnp.ndarray, y: jnp.ndarray, eta: float) -> jnp.ndarray:
        resid = y - fwd_mean(th)
        ll = -0.5 * jnp.sum((resid / SIGMA) ** 2, axis=-1)
        lp = -0.5 * jnp.sum(((th - PRIOR_MU) / PRIOR_SD) ** 2, axis=-1)
        return eta * ll + lp

    def init_t4_model(key: jax.Array, has_eta: bool = False):
        k1, k2 = random.split(key)
        enc = init_mlp(k1, [N_OBS, 128, 64, 16])
        cfm = init_ot_cfm(k2, dim=D_TH, cond_dim=16 + (1 if has_eta else 0), hidden=160)
        return {"enc": enc, "cfm": cfm}

    def encode_t4(p, y: jnp.ndarray, robust: bool = False) -> jnp.ndarray:
        y_in = jnp.arcsinh(y / 1.5) * 1.5 if robust else y
        return apply_mlp(p["enc"], y_in)

    p_std = init_t4_model(random.PRNGKey(401), has_eta=False)
    p_rob = init_t4_model(random.PRNGKey(402), has_eta=False)
    p_sh = init_t4_model(random.PRNGKey(403), has_eta=True)

    opt_4 = optax.adamw(optax.cosine_decay_schedule(2.5e-3, 4500, alpha=0.05), weight_decay=1e-4)
    st_std, st_rob, st_sh = opt_4.init(p_std), opt_4.init(p_rob), opt_4.init(p_sh)

    def make_step_t4(robust: bool):
        @jax.jit
        def _step(p, ost, key):
            k1, k2, k3, k4 = random.split(key, 4)
            th1 = sample_prior_t4(k1, 256)
            y = fwd_mean(th1) + SIGMA * random.normal(k2, (256, N_OBS))
            th0 = random.normal(k3, th1.shape)
            t = random.uniform(k4, (256,))
            xt = (1.0 - t[:, None]) * th0 + t[:, None] * th1

            def loss_fn(pp):
                s = encode_t4(pp, y, robust=robust)
                vt = cfm_velocity(pp["cfm"], xt, t, s)
                reg = 1e-3 * jnp.mean(s**2) if robust else 0.0
                return jnp.mean((vt - (th1 - th0)) ** 2) + reg

            loss, grads = value_and_grad(loss_fn)(p)
            upd, ost = opt_4.update(grads, ost, p)
            return optax.apply_updates(p, upd), ost, loss

        return _step

    step_std = make_step_t4(robust=False)
    step_rob = make_step_t4(robust=True)

    @jax.jit
    def step_sh(p, ost, key):
        k1, k2, k3, k4, k5, k6 = random.split(key, 6)
        th1 = sample_prior_t4(k1, 256)
        u_eta = random.uniform(k5, (256, 1))
        eta_cont = jnp.exp(jnp.log(ETA_MIN) * (1.0 - u_eta))
        is_one = random.bernoulli(k6, 0.25, shape=(256, 1))
        eta = jnp.where(is_one, 1.0, eta_cont)
        y_coarse = fwd_mean(th1) + (SIGMA / jnp.sqrt(eta)) * random.normal(k2, (256, N_OBS))
        th0 = random.normal(k3, th1.shape)
        t = random.uniform(k4, (256,))
        xt = (1.0 - t[:, None]) * th0 + t[:, None] * th1
        eta_feat = jnp.log(eta) / abs(math.log(ETA_MIN))

        def loss_fn(pp):
            s = encode_t4(pp, y_coarse, robust=False)
            cond = jnp.concatenate([s, eta_feat], axis=-1)
            vt = cfm_velocity(pp["cfm"], xt, t, cond)
            return jnp.mean((vt - (th1 - th0)) ** 2)

        loss, grads = value_and_grad(loss_fn)(p)
        upd, ost = opt_4.update(grads, ost, p)
        return optax.apply_updates(p, upd), ost, loss

    k_tr4 = random.PRNGKey(410)
    for _ in range(4500):
        k_tr4, k1, k2, k3 = random.split(k_tr4, 4)
        p_std, st_std, l_s = step_std(p_std, st_std, k1)
        p_rob, st_rob, l_r = step_rob(p_rob, st_rob, k2)
        p_sh, st_sh, l_sh = step_sh(p_sh, st_sh, k3)
    jax.block_until_ready(l_sh)
    print(f"  [Task4] All 3 CFM models trained in {time.perf_counter()-t0:.1f}s", flush=True)

    @jax.jit
    def sample_sh_64(y_b, etas, key):
        s = encode_t4(p_sh, y_b, robust=False)
        ef = (jnp.log(etas)[:, None]) / abs(math.log(ETA_MIN))
        cond = jnp.concatenate([s, ef], axis=-1)
        return vmap(lambda c, k: cfm_sample_heun(p_sh["cfm"], k, c, 64, D_TH, 16))(cond, random.split(key, y_b.shape[0]))

    @jax.jit
    def sample_sh_256(y_b, etas, key):
        s = encode_t4(p_sh, y_b, robust=False)
        ef = (jnp.log(etas)[:, None]) / abs(math.log(ETA_MIN))
        cond = jnp.concatenate([s, ef], axis=-1)
        return vmap(lambda c, k: cfm_sample_heun(p_sh["cfm"], k, c, 256, D_TH, 16))(cond, random.split(key, y_b.shape[0]))

    @jax.jit
    def sample_std_256(y_b, key):
        s = encode_t4(p_std, y_b, robust=False)
        return vmap(lambda c, k: cfm_sample_heun(p_std["cfm"], k, c, 256, D_TH, 16))(s, random.split(key, y_b.shape[0]))

    @jax.jit
    def sample_rob_256(y_b, key):
        s = encode_t4(p_rob, y_b, robust=True)
        return vmap(lambda c, k: cfm_sample_heun(p_rob["cfm"], k, c, 256, D_TH, 16))(s, random.split(key, y_b.shape[0]))

    # 1,500 R0 reference + 400 R0 calibration datasets -> EXACT exchangeable order statistic ceil(401*0.975)=391 (M9!)
    th_ref0 = sample_prior_t4(random.PRNGKey(420), 1500)
    y_ref0 = fwd_mean(th_ref0) + SIGMA * random.normal(random.PRNGKey(421), (1500, N_OBS))
    s_ref_std = np.asarray(encode_t4(p_std, y_ref0, robust=False), dtype=np.float64)
    s_ref_sh = np.asarray(encode_t4(p_sh, y_ref0, robust=False), dtype=np.float64)
    s_sh_mu = s_ref_sh.mean(axis=0)
    s_sh_inv_cov = np.linalg.inv(np.cov(s_ref_sh, rowvar=False) + 1e-4 * np.eye(16))

    N_CAL_T4 = 400
    th_cal0 = sample_prior_t4(random.PRNGKey(422), N_CAL_T4)
    y_cal0 = fwd_mean(th_cal0) + SIGMA * random.normal(random.PRNGKey(423), (N_CAL_T4, N_OBS))
    mmd_cal0 = summary_mmd_score(s_ref_std[:800], np.asarray(encode_t4(p_std, y_cal0, robust=False), dtype=np.float64))
    mmd_q95 = exchangeable_order_statistic_threshold(mmd_cal0, channel_alpha=0.05)

    pilot_cal = np.asarray(sample_sh_64(y_cal0, jnp.ones(N_CAL_T4), random.PRNGKey(424)), dtype=np.float64)
    th_hat_cal = pilot_cal.mean(axis=1)
    resid_cal = np.asarray(y_cal0, dtype=np.float64) - np.asarray(fwd_mean(jnp.asarray(th_hat_cal)), dtype=np.float64)
    tau_cal = ar1_prewhitened_hac(resid_cal, SIGMA, d_params=D_TH, hac_lags=6)
    s_cal_sh = np.asarray(encode_t4(p_sh, y_cal0, robust=False), dtype=np.float64)
    diff_c = s_cal_sh - s_sh_mu[None, :]
    ood_cal = np.sqrt(np.maximum(np.einsum("mi,ij,mj->m", diff_c, s_sh_inv_cov, diff_c), 0.0))

    # Exact exchangeable order statistic ceil((400+1)*(1-0.025)) = 391 of 400 (M9!)
    tau_thresh = exchangeable_order_statistic_threshold(tau_cal, channel_alpha=0.025)
    ood_thresh = exchangeable_order_statistic_threshold(ood_cal, channel_alpha=0.025)
    print(f"  [Task4] Exact exchangeable null gates (order stat 391/400): tau_thresh={tau_thresh:.3f}, ood_thresh={ood_thresh:.3f}, MMD_q95={mmd_q95:.4f}", flush=True)

    N_PER_REG = 50
    t_np = np.asarray(t_grid, dtype=np.float64)
    rng_4 = np.random.default_rng(430)

    def make_regime(reg_name: str, seed_off: int) -> Tuple[np.ndarray, np.ndarray]:
        th = np.asarray(sample_prior_t4(random.PRNGKey(440 + seed_off), N_PER_REG), dtype=np.float64)
        if reg_name == "R4_cov_shift":
            shifts = np.array([1.9, -0.8, 1.1, -1.8])
            th = th + shifts[None, :]
        f_true = np.asarray(fwd_mean(jnp.asarray(th, dtype=jnp.float32)), dtype=np.float64)
        if reg_name == "R0_well_spec":
            y = f_true + rng_4.normal(0.0, SIGMA, size=(N_PER_REG, N_OBS))
        elif reg_name == "R1_outliers":
            y = f_true + rng_4.normal(0.0, SIGMA, size=(N_PER_REG, N_OBS))
            for m in range(N_PER_REG):
                idx_o = rng_4.choice(N_OBS, size=6, replace=False)
                y[m, idx_o] += rng_4.normal(0.0, 7.0 * SIGMA, size=6)
        elif reg_name == "R2_ar1_overdisp":
            rho = 0.75
            sd_m = 2.5 * SIGMA
            eps = np.zeros((N_PER_REG, N_OBS))
            eps[:, 0] = rng_4.normal(0.0, sd_m, size=N_PER_REG)
            innov_sd = sd_m * math.sqrt(1.0 - rho * rho)
            for t_i in range(1, N_OBS):
                eps[:, t_i] = rho * eps[:, t_i - 1] + rng_4.normal(0.0, innov_sd, size=N_PER_REG)
            y = f_true + eps
        elif reg_name == "R3_struct_bias":
            bias = 0.45 * np.sin(1.8 * t_np + 0.5) + 0.14 * ((t_np - 2.0) ** 2 - 1.33)
            y = f_true + bias[None, :] + rng_4.normal(0.0, SIGMA, size=(N_PER_REG, N_OBS))
        elif reg_name == "R4_cov_shift":
            y = f_true + rng_4.normal(0.0, 1.8 * SIGMA, size=(N_PER_REG, N_OBS))
        else:
            raise ValueError(reg_name)
        return th, y

    @jax.jit
    def oracle_hmc_batch(y_b, etas, init_mu, key):
        def one_ds(y_one, eta_one, mu0, k):
            lp = lambda th: log_post_t4(th, y_one, eta_one)
            init_8 = mu0[None, :] + 0.15 * random.normal(k, (8, D_TH))
            inv_m = jnp.clip((0.12 / jnp.sqrt(eta_one)) * jnp.ones(D_TH), 0.05, 1.0)
            return run_warm_preconditioned_hmc(lp, k, init_8, inv_m, step_size=0.06, n_chains=8, n_burn=80, n_samples=120, n_leapfrog=10)

        return vmap(one_ds)(y_b, etas, init_mu, random.split(key, y_b.shape[0]))

    def eval_samples(draws: np.ndarray, th_true: np.ndarray, check_draws: np.ndarray | None = None) -> Dict[str, float]:
        # draws: (M, S, 4), th_true: (M, 4); check_draws: independent fresh draws for out-of-sample ellipsoid content!
        m_cnt = draws.shape[0]
        mu = draws.mean(axis=1)
        rmse = float(np.sqrt(np.mean((mu - th_true) ** 2)))
        q_lo = np.quantile(draws, 0.025, axis=1)
        q_hi = np.quantile(draws, 0.975, axis=1)
        marg_hits = ((th_true >= q_lo) & (th_true <= q_hi)).astype(np.float64)
        marg_cov = float(np.mean(marg_hits))
        # Dataset-level clustered SE for marginal coverage (averaging across 4 coordinates per dataset)
        marg_ds = marg_hits.mean(axis=1)
        marg_cov_se = float(np.std(marg_ds, ddof=1) / math.sqrt(m_cnt))
        width = float(np.mean(q_hi - q_lo))

        # Joint Gaussian chi2_4(0.95) ellipsoid coverage + independent fresh-draw posterior content check!
        joint_hits = []
        emp_joint_hits = []
        post_contents_insample = []
        post_contents_indep = []
        for m in range(m_cnt):
            cov = np.cov(draws[m], rowvar=False) + 1e-5 * np.eye(D_TH)
            inv_cov = np.linalg.inv(cov)
            diff_true = th_true[m] - mu[m]
            d2_true = float(diff_true @ inv_cov @ diff_true)
            joint_hits.append(d2_true <= 9.48773)
            # In-sample ellipsoid mass & empirical 95%-content Mahalanobis ellipsoid
            diff_s = draws[m] - mu[m][None, :]
            d2_s = np.einsum("si,ij,sj->s", diff_s, inv_cov, diff_s)
            post_contents_insample.append(float(np.mean(d2_s <= 9.48773)))
            q95_d2 = float(np.quantile(d2_s, 0.95))
            emp_joint_hits.append(d2_true <= q95_d2)
            # Independent out-of-sample draws from the exact same approximate posterior
            if check_draws is not None:
                diff_chk = check_draws[m] - mu[m][None, :]
                d2_chk = np.einsum("si,ij,sj->s", diff_chk, inv_cov, diff_chk)
                post_contents_indep.append(float(np.mean(d2_chk <= 9.48773)))

        joint_cov = float(np.mean(joint_hits))
        joint_cov_se = float(math.sqrt(max(joint_cov * (1.0 - joint_cov), 0.0) / m_cnt))
        out_d = {
            "marg_cov95": marg_cov,
            "marg_cov95_se": marg_cov_se,
            "joint_cov95": joint_cov,
            "joint_cov95_se": joint_cov_se,
            "emp_joint_cov95": float(np.mean(emp_joint_hits)),
            "ellipsoid_post_content": float(np.mean(post_contents_indep)) if post_contents_indep else float(np.mean(post_contents_insample)),
            "ellipsoid_post_content_insample": float(np.mean(post_contents_insample)),
            "rmse": rmse,
            "ci_width": width,
        }
        return out_d

    regimes = ["R0_well_spec", "R1_outliers", "R2_ar1_overdisp", "R3_struct_bias", "R4_cov_shift"]
    t4_results = []
    # Warmup on EXACT matched batch size N_PER_REG = 50 (fixes M7 batch-2 warmup mismatch!)
    _ = sample_sh_64(jnp.zeros((N_PER_REG, N_OBS)), jnp.ones(N_PER_REG), random.PRNGKey(1)).block_until_ready()
    _ = sample_sh_256(jnp.zeros((N_PER_REG, N_OBS)), jnp.ones(N_PER_REG), random.PRNGKey(1)).block_until_ready()
    _ = sample_std_256(jnp.zeros((N_PER_REG, N_OBS)), random.PRNGKey(2)).block_until_ready()
    _ = sample_rob_256(jnp.zeros((N_PER_REG, N_OBS)), random.PRNGKey(3)).block_until_ready()

    for r_idx, r_name in enumerate(regimes):
        th_true, y_reg = make_regime(r_name, r_idx * 10)
        y_j = jnp.asarray(y_reg, dtype=jnp.float32)

        mmd_r = summary_mmd_score(s_ref_std[:800], np.asarray(encode_t4(p_std, y_j, robust=False), dtype=np.float64))
        mmd_flag_pct = float(100.0 * np.mean(mmd_r > mmd_q95))

        t_s0 = time.perf_counter()
        dr_std = np.asarray(sample_std_256(y_j, random.PRNGKey(450 + r_idx)).block_until_ready(), dtype=np.float64)
        std_ms = (time.perf_counter() - t_s0) * 1000.0 / N_PER_REG
        dr_std_chk = np.asarray(sample_std_256(y_j, random.PRNGKey(1450 + r_idx)).block_until_ready(), dtype=np.float64)

        dr_rob = np.asarray(sample_rob_256(y_j, random.PRNGKey(460 + r_idx)).block_until_ready(), dtype=np.float64)
        dr_rob_chk = np.asarray(sample_rob_256(y_j, random.PRNGKey(1460 + r_idx)).block_until_ready(), dtype=np.float64)

        t_sh0 = time.perf_counter()
        pilot = np.asarray(sample_sh_64(y_j, jnp.ones(N_PER_REG), random.PRNGKey(470 + r_idx)).block_until_ready(), dtype=np.float64)
        th_hat = pilot.mean(axis=1)
        resid = y_reg - np.asarray(fwd_mean(jnp.asarray(th_hat, dtype=jnp.float32)), dtype=np.float64)
        tau_r = ar1_prewhitened_hac(resid, SIGMA, d_params=D_TH, hac_lags=6)
        s_obs = np.asarray(encode_t4(p_sh, y_j, robust=False), dtype=np.float64)
        diff_o = s_obs - s_sh_mu[None, :]
        ood_r = np.sqrt(np.maximum(np.einsum("mi,ij,mj->m", diff_o, s_sh_inv_cov, diff_o), 0.0))

        flagged = (tau_r > tau_thresh) | (ood_r > ood_thresh)
        eta_hac = 1.0 / np.maximum(tau_r, 1.0)
        ood_ex = np.maximum(0.0, ood_r / ood_thresh - 1.0)
        eta_ood = 1.0 / (1.0 + 4.0 * ood_ex**2)
        eta_star = np.where(flagged, np.clip(np.minimum(eta_hac, eta_ood), ETA_MIN, 1.0), 1.0).astype(np.float32)

        dr_sh = np.asarray(sample_sh_256(y_j, jnp.asarray(eta_star), random.PRNGKey(480 + r_idx)).block_until_ready(), dtype=np.float64)
        sh_ms = (time.perf_counter() - t_sh0) * 1000.0 / N_PER_REG
        # Independent fresh draws strictly for out-of-sample ellipsoid content check (outside timer!)
        dr_sh_chk = np.asarray(sample_sh_256(y_j, jnp.asarray(eta_star), random.PRNGKey(1480 + r_idx)).block_until_ready(), dtype=np.float64)

        dr_orc1 = np.asarray(oracle_hmc_batch(y_j, jnp.ones(N_PER_REG), jnp.asarray(th_hat, dtype=jnp.float32), random.PRNGKey(490 + r_idx)).block_until_ready(), dtype=np.float64)
        dr_orc_gb = np.asarray(oracle_hmc_batch(y_j, jnp.asarray(eta_star), jnp.asarray(th_hat, dtype=jnp.float32), random.PRNGKey(500 + r_idx)).block_until_ready(), dtype=np.float64)

        # Direct posterior distributional W1 distance between Aegis L3 and Exact HMC Gen-Bayes Oracle (M9!)
        w1_vs_oracle_gb = float(np.mean([marginal_w1(dr_sh[m], dr_orc_gb[m]) for m in range(N_PER_REG)]))

        m_std = eval_samples(dr_std, th_true, check_draws=dr_std_chk)
        m_rob = eval_samples(dr_rob, th_true, check_draws=dr_rob_chk)
        m_sh = eval_samples(dr_sh, th_true, check_draws=dr_sh_chk)
        m_o1 = eval_samples(dr_orc1, th_true)
        m_ogb = eval_samples(dr_orc_gb, th_true)

        row = {
            "regime": r_name,
            "n_datasets": N_PER_REG,
            "bf_mmd_flagged_pct": mmd_flag_pct,
            "aegis_tempered_pct": float(100.0 * np.mean(flagged)),
            "eta_mean": float(np.mean(eta_star)),
            "eta_median": float(np.median(eta_star)),
            "eta_q10": float(np.quantile(eta_star, 0.10)),
            "eta_q90": float(np.quantile(eta_star, 0.90)),
            "eta_values": [float(v) for v in eta_star],
            "mean_tau_hac": float(np.mean(tau_r)),
            "w1_aegis_vs_oracle_gb": w1_vs_oracle_gb,
            "std_cfm": {**m_std, "ms": std_ms},
            "arcsinh_l2_cfm": m_rob,
            "oracle_eta1": m_o1,
            "aegis_l3": {**m_sh, "ms": sh_ms},
            "oracle_gb": m_ogb,
        }
        t4_results.append(row)
        print(
            f"  [Task4 {r_name}] Std={m_std['marg_cov95']*100:.1f}%/{m_std['joint_cov95']*100:.1f}% | "
            f"Aegis-L3={m_sh['marg_cov95']*100:.1f}%/{m_sh['joint_cov95']*100:.1f}% (indep_content={m_sh['ellipsoid_post_content']*100:.1f}%, "
            f"W1_vs_GB={w1_vs_oracle_gb:.3f}, med eta={row['eta_median']:.3f}, temp={row['aegis_tempered_pct']:.0f}%) | "
            f"OracleGB={m_ogb['marg_cov95']*100:.1f}%/{m_ogb['joint_cov95']*100:.1f}%",
            flush=True,
        )

    return {
        "null_gates": {
            "n_cal": N_CAL_T4,
            "order_stat_1idx": 391,
            "tau_thresh": tau_thresh,
            "ood_thresh": ood_thresh,
            "mmd_q95": mmd_q95,
        },
        "regimes": t4_results,
    }


# =============================================================================
# 5. TASK 5: Cycle-Consistent Pairwise Model Comparison (K=5 + M6 + Shift + Fault)
# =============================================================================


def run_task_5() -> Dict[str, Any]:
    print("\n=== Running Task 5 (Cycle-Consistent Model Comparison: K=5 + M6 + Shift + Fault) ===", flush=True)
    t0 = time.perf_counter()
    K_MOD = 5
    N_PT = 40
    x_grid = np.linspace(-1.0, 1.0, N_PT, dtype=np.float64)
    a0, b0 = 2.0, 0.5

    def nig_logz(y_mat: np.ndarray, X: np.ndarray, prec0: float = 1.0) -> np.ndarray:
        n, p = X.shape
        V0_inv = prec0 * np.eye(p)
        Vn_inv = V0_inv + X.T @ X
        _, ld0 = np.linalg.slogdet(V0_inv)
        _, ldn = np.linalg.slogdet(Vn_inv)
        Vn = np.linalg.inv(Vn_inv)
        xty = y_mat @ X
        mn = xty @ Vn
        yty = np.sum(y_mat**2, axis=1)
        quad = yty - np.sum(mn * xty, axis=1)
        an = a0 + 0.5 * n
        bn = b0 + 0.5 * np.maximum(quad, 0.0)
        return (
            0.5 * (ld0 - ldn)
            + a0 * np.log(b0)
            - an * np.log(bn)
            + sp_gammaln(an)
            - sp_gammaln(a0)
            - 0.5 * n * np.log(2.0 * np.pi)
        )

    X1 = np.stack([np.ones(N_PT), x_grid], axis=1)
    X2 = np.stack([np.ones(N_PT), x_grid, x_grid**2], axis=1)

    def exact_log_z_all(
        y_mat: np.ndarray, n_gl: int = 64, n_is_m4: int = 8192, seed_m4: int = 555
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute exact/high-precision log Z for M1..M5 with UNCLIPPED M4 density & MCSE (M10!)."""
        m = y_mat.shape[0]
        lz = np.zeros((m, K_MOD), dtype=np.float64)
        lz[:, 0] = nig_logz(y_mat, X1)
        lz[:, 1] = nig_logz(y_mat, X2)

        gl_u, gl_w = np.polynomial.legendre.leggauss(n_gl)
        omegas = np.pi + (gl_u + 1.0) * np.pi
        w_gl = 0.5 * gl_w
        rhos = 0.25 + 0.35 * (gl_u + 1.0)

        l3_grid = np.zeros((m, len(omegas)))
        for idx, om in enumerate(omegas):
            X3 = np.stack([np.ones(N_PT), np.sin(om * x_grid), np.cos(om * x_grid)], axis=1)
            l3_grid[:, idx] = nig_logz(y_mat, X3) + np.log(w_gl[idx])
        lz[:, 2] = sp_logsumexp(l3_grid, axis=1)

        # M4: Linear Student-t (nu=2.5) with 100% consistent UNCLIPPED log_sig proposal & Jacobian!
        rng_m4 = np.random.default_rng(seed_m4)
        nu4 = 2.5
        df_q = 8.0
        c4 = sp_gammaln(0.5 * (nu4 + 1.0)) - sp_gammaln(0.5 * nu4) - 0.5 * np.log(nu4 * np.pi)
        cq = sp_gammaln(0.5 * (df_q + 1.0)) - sp_gammaln(0.5 * df_q) - 0.5 * np.log(df_q * np.pi)
        m4_mcses = np.zeros(m, dtype=np.float64)

        for i in range(m):
            yi = y_mat[i]
            beta_hat = np.linalg.lstsq(X1, yi, rcond=None)[0]
            res = yi - X1 @ beta_hat
            sig_hat = max(float(np.median(np.abs(res))) * 1.4826, 0.15)
            # Sample (beta0, beta1, log_sig) from t_8 proposal (NO clipping of prop_ls -> exact density!)
            prop_b = beta_hat[None, :] + rng_m4.standard_t(df_q, size=(n_is_m4, 2)) * (sig_hat * 0.55)
            prop_ls = np.log(sig_hat) + rng_m4.standard_t(df_q, size=(n_is_m4,)) * 0.35
            prop_s = np.exp(prop_ls)

            lq_b = np.sum(
                cq - np.log(sig_hat * 0.55) - 0.5 * (df_q + 1.0) * np.log1p(((prop_b - beta_hat[None, :]) / (sig_hat * 0.55)) ** 2 / df_q),
                axis=1,
            )
            lq_ls = cq - np.log(0.35) - 0.5 * (df_q + 1.0) * np.log1p(((prop_ls - np.log(sig_hat)) / 0.35) ** 2 / df_q)

            # Prior IG(a0, b0) on sigma^2 with exact change-of-variables Jacobian d(sigma^2)/d(log sigma) = 2 sigma^2:
            # log p(log_sig) = a0 log(b0) - gammaln(a0) - 2*a0*log_sig - b0*exp(-2*log_sig) + log(2)
            lp_sig2 = a0 * np.log(b0) - sp_gammaln(a0) - 2.0 * a0 * prop_ls - b0 * np.exp(-2.0 * prop_ls) + np.log(2.0)
            lp_b = np.sum(-0.5 * np.log(2.0 * np.pi) - prop_ls[:, None] - 0.5 * (prop_b / prop_s[:, None]) ** 2, axis=1)
            pred = prop_b @ X1.T
            z = (yi[None, :] - pred) / prop_s[:, None]
            ll = np.sum(c4 - prop_ls[:, None] - 0.5 * (nu4 + 1.0) * np.log1p((z * z) / nu4), axis=1)

            lw_m4 = ll + lp_b + lp_sig2 - lq_b - lq_ls
            lw_max = float(np.max(lw_m4))
            w_rel = np.exp(lw_m4 - lw_max)
            z_mean = float(np.mean(w_rel))
            z_se = float(np.std(w_rel, ddof=1) / math.sqrt(n_is_m4))
            lz[i, 3] = lw_max + math.log(z_mean)
            m4_mcses[i] = z_se / max(z_mean, 1e-300)

        l5_grid = np.zeros((m, len(rhos)))
        for idx, rho in enumerate(rhos):
            s_r = math.sqrt(1.0 - rho * rho)
            yw = np.empty_like(y_mat)
            yw[:, 0] = s_r * y_mat[:, 0]
            yw[:, 1:] = y_mat[:, 1:] - rho * y_mat[:, :-1]
            X5 = np.ones((N_PT, 1))
            Xw = np.empty_like(X5)
            Xw[0] = s_r * X5[0]
            Xw[1:] = X5[1:] - rho * X5[:-1]
            l5_grid[:, idx] = nig_logz(yw, Xw) + 0.5 * math.log(1.0 - rho * rho) + np.log(w_gl[idx])
        lz[:, 4] = sp_logsumexp(l5_grid, axis=1)
        return lz, m4_mcses

    def sample_model_data(rng: np.random.Generator, model_id: int, n_ds: int):
        sig2 = 1.0 / rng.gamma(a0, 1.0 / b0, size=n_ds)
        sig = np.sqrt(sig2)
        if model_id == 0:
            beta = rng.normal(0.0, sig[:, None], size=(n_ds, 2))
            return beta @ X1.T + rng.normal(0.0, sig[:, None], size=(n_ds, N_PT))
        if model_id == 1:
            beta = rng.normal(0.0, sig[:, None], size=(n_ds, 3))
            return beta @ X2.T + rng.normal(0.0, sig[:, None], size=(n_ds, N_PT))
        if model_id == 2:
            om = rng.uniform(np.pi, 3.0 * np.pi, size=n_ds)
            beta = rng.normal(0.0, sig[:, None], size=(n_ds, 3))
            out = np.zeros((n_ds, N_PT))
            for i in range(n_ds):
                X3 = np.stack([np.ones(N_PT), np.sin(om[i] * x_grid), np.cos(om[i] * x_grid)], axis=1)
                out[i] = X3 @ beta[i] + rng.normal(0.0, sig[i], size=N_PT)
            return out
        if model_id == 3:
            beta = rng.normal(0.0, sig[:, None], size=(n_ds, 2))
            return beta @ X1.T + sig[:, None] * rng.standard_t(2.5, size=(n_ds, N_PT))
        if model_id == 4:
            rho = rng.uniform(0.25, 0.95, size=n_ds)
            mu = rng.normal(0.0, sig, size=n_ds)
            out = np.zeros((n_ds, N_PT))
            for i in range(n_ds):
                e = np.zeros(N_PT)
                e[0] = rng.normal(0.0, sig[i] / math.sqrt(1.0 - rho[i] ** 2))
                for t in range(1, N_PT):
                    e[t] = rho[i] * e[t - 1] + rng.normal(0.0, sig[i])
                out[i] = mu[i] + e
            return out
        if model_id == 5:
            out = np.zeros((n_ds, N_PT))
            for i in range(n_ds):
                amp = rng.uniform(1.5, 3.0)
                step = amp * np.where(x_grid > rng.uniform(-0.3, 0.3), 1.0, -1.0)
                chirp = 0.8 * np.sin(10.0 * x_grid**2)
                out[i] = step + chirp + rng.normal(0.0, 0.25, size=N_PT)
            return out
        if model_id == 6:
            # Condition C: preserve true base model labels (M10!)
            base_m = rng.integers(0, K_MOD, size=n_ds)
            out = np.zeros((n_ds, N_PT))
            for i in range(n_ds):
                y0 = sample_model_data(rng, int(base_m[i]), 1)[0]
                out[i] = 4.5 * y0 + rng.choice([-6.0, 6.0])
            return out, base_m.astype(np.int32)
        raise ValueError(model_id)

    rng_5 = np.random.default_rng(5050)
    y_tr = np.vstack([sample_model_data(rng_5, m, 5000) for m in range(K_MOD)]).astype(np.float32)
    l_tr = np.repeat(np.arange(K_MOD), 5000).astype(np.int32)
    perm_tr = rng_5.permutation(y_tr.shape[0])
    y_tr, l_tr = y_tr[perm_tr], l_tr[perm_tr]

    # STRICTLY STRATIFIED validation split across ALL 5 models M1..M5 (fixes M10!)
    # MMD reference: 200 per model = 1,000; Calibration: 300 per model = 1,500 (disjoint, balanced!)
    y_val_ref_l, l_val_ref_l = [], []
    y_val_cal_l, l_val_cal_l = [], []
    for m in range(K_MOD):
        ym = sample_model_data(rng_5, m, 500).astype(np.float32)
        y_val_ref_l.append(ym[:200])
        l_val_ref_l.append(np.full(200, m, dtype=np.int32))
        y_val_cal_l.append(ym[200:500])
        l_val_cal_l.append(np.full(300, m, dtype=np.int32))
    y_val_ref = np.vstack(y_val_ref_l)
    l_val_ref = np.concatenate(l_val_ref_l)
    y_val_cal = np.vstack(y_val_cal_l)
    l_val_cal = np.concatenate(l_val_cal_l)
    p_ref = rng_5.permutation(y_val_ref.shape[0])
    p_cal = rng_5.permutation(y_val_cal.shape[0])
    y_val_ref, l_val_ref = y_val_ref[p_ref], l_val_ref[p_ref]
    y_val_cal, l_val_cal = y_val_cal[p_cal], l_val_cal[p_cal]
    assert np.all(np.bincount(l_val_ref, minlength=K_MOD) == 200)
    assert np.all(np.bincount(l_val_cal, minlength=K_MOD) == 300)

    y_cond_a = np.vstack([sample_model_data(rng_5, m, 20) for m in range(K_MOD)]).astype(np.float32)
    l_cond_a = np.repeat(np.arange(K_MOD), 20).astype(np.int32)
    y_cond_b = sample_model_data(rng_5, 5, 100).astype(np.float32)
    y_cond_c_raw, l_cond_c = sample_model_data(rng_5, 6, 100)
    y_cond_c = y_cond_c_raw.astype(np.float32)

    # High-precision evidence reference + 4x budget validation check (M10!)
    lz_a, m4_mcses = exact_log_z_all(y_cond_a.astype(np.float64), n_gl=64, n_is_m4=8192, seed_m4=555)
    lz_a_4x, m4_mcses_4x = exact_log_z_all(y_cond_a.astype(np.float64), n_gl=256, n_is_m4=32768, seed_m4=999)
    ref_check = {
        "m3_max_4x_diff": float(np.max(np.abs(lz_a[:, 2] - lz_a_4x[:, 2]))),
        "m4_max_4x_diff": float(np.max(np.abs(lz_a[:, 3] - lz_a_4x[:, 3]))),
        "m5_max_4x_diff": float(np.max(np.abs(lz_a[:, 4] - lz_a_4x[:, 4]))),
        "m4_mean_mcse": float(np.mean(m4_mcses)),
        "m4_max_mcse": float(np.max(m4_mcses)),
        "m4_4x_mean_mcse": float(np.mean(m4_mcses_4x)),
    }
    print(
        f"  [Task5] 4x Evidence Ref Check: M3 max|d|={ref_check['m3_max_4x_diff']:.2e}, "
        f"M4 max|d|={ref_check['m4_max_4x_diff']:.2e} (mean MCSE={ref_check['m4_mean_mcse']:.2e}), "
        f"M5 max|d|={ref_check['m5_max_4x_diff']:.2e}",
        flush=True,
    )
    # Use the 4x ultra-accurate reference for evaluation
    lz_a = lz_a_4x
    exact_probs_a = np.exp(lz_a - sp_logsumexp(lz_a, axis=1, keepdims=True))
    exact_acc_a = float(np.mean(np.argmax(exact_probs_a, axis=1) == l_cond_a))

    def featurize(y: jnp.ndarray) -> jnp.ndarray:
        mu = jnp.mean(y, axis=-1, keepdims=True)
        sd = jnp.std(y, axis=-1, keepdims=True) + 1e-4
        dy = y[:, 1:] - y[:, :-1]
        d2y = dy[:, 1:] - dy[:, :-1]
        ac1 = jnp.sum((y[:, 1:] - mu) * (y[:, :-1] - mu), axis=-1, keepdims=True) / (N_PT * sd * sd)
        stats = jnp.concatenate([
            jnp.arcsinh(mu), jnp.log(sd),
            jnp.log(jnp.std(dy, axis=-1, keepdims=True) + 1e-4),
            jnp.log(jnp.std(d2y, axis=-1, keepdims=True) + 1e-4),
            ac1,
            jnp.arcsinh(jnp.max(jnp.abs(y), axis=-1, keepdims=True)),
        ], axis=-1)
        return jnp.concatenate([jnp.arcsinh(y / 2.0), stats], axis=-1)

    F_DIM = N_PT + 6
    f_tr = featurize(jnp.asarray(y_tr))
    f_val_ref = featurize(jnp.asarray(y_val_ref))
    f_val_cal = featurize(jnp.asarray(y_val_cal))
    f_a = featurize(jnp.asarray(y_cond_a))
    f_b = featurize(jnp.asarray(y_cond_b))
    f_c = featurize(jnp.asarray(y_cond_c))

    p_soft = init_mlp(random.PRNGKey(501), [F_DIM, 144, 112, 64, K_MOD])
    p_evid = init_mlp(random.PRNGKey(502), [F_DIM, 144, 112, 64, K_MOD])

    hodge = PairwiseGraphHodge(k_models=K_MOD)
    edges = hodge.edges
    n_edges = hodge.n_edges
    B_np = hodge.B
    C_j = jnp.asarray(hodge.C, dtype=jnp.float32)

    def init_edge_nets(seed: int):
        keys = random.split(random.PRNGKey(seed), n_edges)
        return [init_mlp(k, [F_DIM, 44, 20, 1]) for k in keys]

    def apply_all_edges(edge_nets, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.stack([apply_mlp(net, x)[..., 0] for net in edge_nets], axis=-1)

    def apply_embed(params, x: jnp.ndarray) -> jnp.ndarray:
        h = x
        for w, b in params[:-1]:
            h = jax.nn.silu(h @ w + b)
        return h

    opt_5 = optax.adamw(optax.cosine_decay_schedule(2.5e-3, 2500, alpha=0.05), weight_decay=1e-4)
    st_soft, st_evid = opt_5.init(p_soft), opt_5.init(p_evid)
    l_tr_j = jnp.asarray(l_tr)

    @jax.jit
    def step_soft(p, ost, key):
        idx = random.randint(key, (256,), 0, f_tr.shape[0])
        xb, yb = f_tr[idx], l_tr_j[idx]
        loss, grads = value_and_grad(lambda pp: jnp.mean(optax.softmax_cross_entropy_with_integer_labels(apply_mlp(pp, xb), yb)))(p)
        upd, ost = opt_5.update(grads, ost, p)
        return optax.apply_updates(p, upd), ost, loss

    @jax.jit
    def step_evid(p, ost, key):
        idx = random.randint(key, (256,), 0, f_tr.shape[0])
        xb, yb = f_tr[idx], l_tr_j[idx]
        y_oh = jax.nn.one_hot(yb, K_MOD)

        def loss_fn(pp):
            ev = jax.nn.softplus(apply_mlp(pp, xb))
            alpha = ev + 1.0
            S = jnp.sum(alpha, axis=-1, keepdims=True)
            p_hat = alpha / S
            mse = jnp.sum((y_oh - p_hat) ** 2 + p_hat * (1.0 - p_hat) / (S + 1.0), axis=-1)
            alpha_tilde = y_oh + (1.0 - y_oh) * alpha
            S_t = jnp.sum(alpha_tilde, axis=-1)
            kl = (
                jsp.gammaln(S_t) - jsp.gammaln(float(K_MOD)) - jnp.sum(jsp.gammaln(alpha_tilde), axis=-1)
                + jnp.sum((alpha_tilde - 1.0) * (jsp.digamma(alpha_tilde) - jsp.digamma(S_t[:, None])), axis=-1)
            )
            return jnp.mean(mse + 0.05 * kl)

        loss, grads = value_and_grad(loss_fn)(p)
        upd, ost = opt_5.update(grads, ost, p)
        return optax.apply_updates(p, upd), ost, loss

    p_pair_raw = init_edge_nets(503)
    p_pair_cyc = init_edge_nets(504)
    st_pr, st_pc = opt_5.init(p_pair_raw), opt_5.init(p_pair_cyc)

    edges_i = jnp.asarray([i for i, _ in edges])
    edges_j = jnp.asarray([j for _, j in edges])

    def make_pair_step(lam_cyc: float):
        @jax.jit
        def step_pair(p, ost, key):
            idx = random.randint(key, (256,), 0, f_tr.shape[0])
            xb, yb = f_tr[idx], l_tr_j[idx]

            def loss_fn(pp):
                r = apply_all_edges(pp, xb)
                is_i = (yb[:, None] == edges_i[None, :]).astype(jnp.float32)
                is_j = (yb[:, None] == edges_j[None, :]).astype(jnp.float32)
                active = is_i + is_j
                bce = optax.sigmoid_binary_cross_entropy(r, is_i)
                # Mean BCE over active edges (4 active edges per sample on K_5)
                l_bce = jnp.sum(bce * active) / jnp.maximum(jnp.sum(active), 1.0)
                r_curl = r @ C_j.T
                l_cyc = jnp.mean(jnp.sum(r_curl**2, axis=-1))
                return l_bce + lam_cyc * l_cyc

            loss, grads = value_and_grad(loss_fn)(p)
            upd, ost = opt_5.update(grads, ost, p)
            return optax.apply_updates(p, upd), ost, loss

        return step_pair

    step_pair_raw = make_pair_step(0.0)
    step_pair_cyc = make_pair_step(0.025)

    k_tr5 = random.PRNGKey(510)
    for _ in range(2500):
        k_tr5, k1, k2, k3, k4 = random.split(k_tr5, 5)
        p_soft, st_soft, _ = step_soft(p_soft, st_soft, k1)
        p_evid, st_evid, _ = step_evid(p_evid, st_evid, k2)
        p_pair_raw, st_pr, _ = step_pair_raw(p_pair_raw, st_pr, k3)
        p_pair_cyc, st_pc, l_pc = step_pair_cyc(p_pair_cyc, st_pc, k4)
    jax.block_until_ready(l_pc)
    print(f"  [Task5] All 4 model-comparison systems trained in {time.perf_counter()-t0:.1f}s", flush=True)

    def soft_eval(f_in):
        logits = np.asarray(apply_mlp(p_soft, f_in), dtype=np.float64)
        sh = logits - np.max(logits, axis=1, keepdims=True)
        p = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
        ent = -np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1)
        return p, ent, logits @ B_np.T

    def evid_eval(f_in):
        ev = np.asarray(jax.nn.softplus(apply_mlp(p_evid, f_in)), dtype=np.float64)
        alpha = ev + 1.0
        S = np.sum(alpha, axis=1, keepdims=True)
        return alpha / S, float(K_MOD) / S[:, 0]

    # Calibrate ALL empirical stratified 95th-percentile operating thresholds on val_cal (300/model = 1,500)
    # using the disjoint stratified reference split val_ref (200/model = 1,000)!
    # Crucially, fit Hybrid channel standardization STRICTLY on val_ref (zero leakage from val_cal!).
    emb_val_ref = np.asarray(apply_embed(p_soft, f_val_ref), dtype=np.float64)
    emb_val_cal = np.asarray(apply_embed(p_soft, f_val_cal), dtype=np.float64)

    _, ent_cal, _ = soft_eval(f_val_cal)
    _, vac_cal = evid_eval(f_val_cal)
    mmd_cal = summary_mmd_score(emb_val_ref, emb_val_cal)

    r_raw_cal = np.asarray(apply_all_edges(p_pair_raw, f_val_cal), dtype=np.float64)
    h_raw_cal = hodge.cycle_holonomy(r_raw_cal)

    r_cyc_ref = np.asarray(apply_all_edges(p_pair_cyc, f_val_ref), dtype=np.float64)
    h_cyc_ref = hodge.cycle_holonomy(r_cyc_ref)
    mmd_ref_loo = summary_mmd_loo_on_ref(emb_val_ref)

    r_cyc_cal = np.asarray(apply_all_edges(p_pair_cyc, f_val_cal), dtype=np.float64)
    h_cyc_cal = hodge.cycle_holonomy(r_cyc_cal)
    h_rel_cal = hodge.relative_holonomy(r_cyc_cal)

    # Leak-free Hybrid standardization fitted strictly on disjoint val_ref (200/model)
    h_mu, h_sd = float(np.mean(h_cyc_ref)), float(np.std(h_cyc_ref)) + 1e-6
    m_mu, m_sd = float(np.mean(mmd_ref_loo)), float(np.std(mmd_ref_loo)) + 1e-6
    hyb_cal = (h_cyc_cal - h_mu) / h_sd + (mmd_cal - m_mu) / m_sd

    th_ent = exchangeable_order_statistic_threshold(ent_cal, channel_alpha=0.05)
    th_vac = exchangeable_order_statistic_threshold(vac_cal, channel_alpha=0.05)
    th_mmd = exchangeable_order_statistic_threshold(mmd_cal, channel_alpha=0.05)
    th_h_raw = exchangeable_order_statistic_threshold(h_raw_cal, channel_alpha=0.05)
    th_h_cyc = exchangeable_order_statistic_threshold(h_cyc_cal, channel_alpha=0.05)
    th_h_rel = exchangeable_order_statistic_threshold(h_rel_cal, channel_alpha=0.05)
    th_hyb = exchangeable_order_statistic_threshold(hyb_cal, channel_alpha=0.05)

    def eval_split(f_in):
        ps, ent, r_soft = soft_eval(f_in)
        pe, vac = evid_eval(f_in)
        mmd = summary_mmd_score(emb_val_ref, np.asarray(apply_embed(p_soft, f_in), dtype=np.float64))
        r_raw = np.asarray(apply_all_edges(p_pair_raw, f_in), dtype=np.float64)
        s_raw, rg_raw, _ = hodge.hodge_project(r_raw)
        h_raw = hodge.cycle_holonomy(r_raw)
        p_raw = hodge.posteriors_from_s(s_raw)

        r_cyc = np.asarray(apply_all_edges(p_pair_cyc, f_in), dtype=np.float64)
        s_cyc, rg_cyc, rc_cyc = hodge.hodge_project(r_cyc)
        h_cyc = hodge.cycle_holonomy(r_cyc)
        h_rel = hodge.relative_holonomy(r_cyc)
        p_cyc = hodge.posteriors_from_s(s_cyc)

        hyb = (h_cyc - h_mu) / h_sd + (mmd - m_mu) / m_sd
        return {
            "p_soft": ps, "ent": ent, "r_soft": r_soft,
            "p_evid": pe, "vac": vac, "mmd": mmd,
            "r_raw": r_raw, "rg_raw": rg_raw, "h_raw": h_raw, "p_raw": p_raw,
            "r_cyc": r_cyc, "rg_cyc": rg_cyc, "rc_cyc": rc_cyc, "h_cyc": h_cyc, "h_rel": h_rel, "p_cyc": p_cyc,
            "hyb": hyb,
        }

    ev_a = eval_split(f_a)
    ev_b = eval_split(f_b)
    ev_c = eval_split(f_c)

    r_true_unclipped = lz_a @ B_np.T
    mse_raw_id = float(np.mean((ev_a["r_cyc"] - r_true_unclipped) ** 2))
    mse_grad_id = float(np.mean((ev_a["rg_cyc"] - r_true_unclipped) ** 2))
    mae_raw_unclipped = float(np.mean(np.abs(ev_a["r_cyc"] - r_true_unclipped)))
    mae_grad_unclipped = float(np.mean(np.abs(ev_a["rg_cyc"] - r_true_unclipped)))
    r_true_clip = np.clip(r_true_unclipped, -20.0, 20.0)
    mae_raw_clip = float(np.mean(np.abs(np.clip(ev_a["r_cyc"], -20.0, 20.0) - r_true_clip)))
    mae_grad_clip = float(np.mean(np.abs(np.clip(ev_a["rg_cyc"], -20.0, 20.0) - r_true_clip)))

    p_esc = ev_a["p_cyc"].copy()
    esc_mask = ev_a["h_cyc"] > th_h_cyc
    p_esc[esc_mask] = exact_probs_a[esc_mask]

    def brier(p, y):
        oh = np.eye(K_MOD)[y]
        return float(np.mean(np.sum((p - oh) ** 2, axis=1)))

    def ood_metrics(score_a, score_ood, p_ood, thresh, true_labels_ood=None):
        y_bin = np.r_[np.zeros(len(score_a)), np.ones(len(score_ood))]
        sc = np.r_[score_a, score_ood]
        r_auc = roc_auc_and_recall(y_bin, sc, fpr_target=0.05)
        achieved_id_fpr = float(np.mean(score_a > thresh))
        flagged = score_ood > thresh
        high_conf = np.max(p_ood, axis=1) > 0.95
        raw_high_conf = float(np.mean(high_conf))
        unflagged_high_conf = float(np.mean(high_conf & (~flagged)))
        out_m = {
            "roc_auc": r_auc["roc_auc"],
            "tpr_at_5fpr": r_auc["recall_at_fpr"],
            "achieved_id_fpr": achieved_id_fpr,
            "flag_rate": float(np.mean(flagged)),
            "raw_halluc_95": raw_high_conf,
            "unflagged_halluc_95": unflagged_high_conf,
            "fpr": r_auc["fpr"], "tpr": r_auc["tpr"],
        }
        if true_labels_ood is not None:
            wrong = np.argmax(p_ood, axis=1) != true_labels_ood
            out_m["raw_conf_wrong_95"] = float(np.mean(high_conf & wrong))
            out_m["unflagged_conf_wrong_95"] = float(np.mean(high_conf & wrong & (~flagged)))
            out_m["raw_conf_correct_95"] = float(np.mean(high_conf & (~wrong)))
            out_m["unflagged_conf_correct_95"] = float(np.mean(high_conf & (~wrong) & (~flagged)))
        return out_m

    cond_b_res = {
        "softmax_entropy": ood_metrics(ev_a["ent"], ev_b["ent"], ev_b["p_soft"], th_ent),
        "evidential_vacuity": ood_metrics(ev_a["vac"], ev_b["vac"], ev_b["p_evid"], th_vac),
        "summary_mmd": ood_metrics(ev_a["mmd"], ev_b["mmd"], ev_b["p_soft"], th_mmd),
        "pairwise_raw_no_reg": ood_metrics(ev_a["h_raw"], ev_b["h_raw"], ev_b["p_raw"], th_h_raw),
        "aegis_holonomy": ood_metrics(ev_a["h_cyc"], ev_b["h_cyc"], ev_b["p_cyc"], th_h_cyc),
        "aegis_rel_holonomy": ood_metrics(ev_a["h_rel"], ev_b["h_rel"], ev_b["p_cyc"], th_h_rel),
        "aegis_hybrid_hol_mmd": ood_metrics(ev_a["hyb"], ev_b["hyb"], ev_b["p_cyc"], th_hyb),
    }
    cond_c_res = {
        "softmax_entropy": ood_metrics(ev_a["ent"], ev_c["ent"], ev_c["p_soft"], th_ent, l_cond_c),
        "evidential_vacuity": ood_metrics(ev_a["vac"], ev_c["vac"], ev_c["p_evid"], th_vac, l_cond_c),
        "summary_mmd": ood_metrics(ev_a["mmd"], ev_c["mmd"], ev_c["p_soft"], th_mmd, l_cond_c),
        "pairwise_raw_no_reg": ood_metrics(ev_a["h_raw"], ev_c["h_raw"], ev_c["p_raw"], th_h_raw, l_cond_c),
        "aegis_holonomy": ood_metrics(ev_a["h_cyc"], ev_c["h_cyc"], ev_c["p_cyc"], th_h_cyc, l_cond_c),
        "aegis_rel_holonomy": ood_metrics(ev_a["h_rel"], ev_c["h_rel"], ev_c["p_cyc"], th_h_rel, l_cond_c),
        "aegis_hybrid_hol_mmd": ood_metrics(ev_a["hyb"], ev_c["hyb"], ev_c["p_cyc"], th_hyb, l_cond_c),
    }

    # Condition D: Single-Edge Fault Localization across all 10 edges
    per_ds_loc, batch_loc, acc_corr, acc_rec, fault_aucs = [], [], [], [], []
    for e_idx in range(n_edges):
        r_cor = ev_a["r_cyc"].copy()
        r_cor[:, e_idx] += rng_5.normal(5.0, 1.0, size=r_cor.shape[0]) * rng_5.choice([-1.0, 1.0], size=r_cor.shape[0])
        s_cor, _, _ = hodge.hodge_project(r_cor)
        h_cor = hodge.cycle_holonomy(r_cor)
        p_cor = hodge.posteriors_from_s(s_cor)
        pred_e, scores_e = hodge.localize_single_edge_fault(r_cor)
        per_ds_loc.append(float(np.mean(pred_e == e_idx)))
        batch_loc.append(int(np.argmax(np.mean(scores_e, axis=0)) == e_idx))
        acc_corr.append(float(np.mean(np.argmax(p_cor, axis=1) == l_cond_a)))
        s_rec, _ = hodge.robust_hodge_drop_localized_edge(r_cor)
        p_rec = hodge.posteriors_from_s(s_rec)
        acc_rec.append(float(np.mean(np.argmax(p_rec, axis=1) == l_cond_a)))
        fault_aucs.append(roc_auc_and_recall(np.r_[np.zeros(100), np.ones(100)], np.r_[ev_a["h_cyc"], h_cor])["roc_auc"])

    # Condition E: Exact Coherent Gradient-Subspace Kernel Test (Theorem 3)
    # Note M4: shifting edge logits while holding inputs/embeddings fixed leaves BOTH H(y) AND Summary-MMD invariant!
    delta_grad = (B_np @ np.array([5.0, 0.0, 0.0, 0.0, 0.0]))[None, :]
    r_coh = ev_a["r_cyc"] + delta_grad
    s_coh, _, _ = hodge.hodge_project(r_coh)
    h_coh = hodge.cycle_holonomy(r_coh)
    p_coh = hodge.posteriors_from_s(s_coh)
    max_dh_coh = float(np.max(np.abs(h_coh - ev_a["h_cyc"])))
    coh_acc = float(np.mean(np.argmax(p_coh, axis=1) == l_cond_a))

    print(
        f"  [Task5] ID Acc: Exact={exact_acc_a:.3f} | Softmax={float(np.mean(np.argmax(ev_a['p_soft'],1)==l_cond_a)):.3f} | "
        f"Aegis-Hodge={float(np.mean(np.argmax(ev_a['p_cyc'],1)==l_cond_a)):.3f} | Unclipped MSE {mse_raw_id:.3f}->{mse_grad_id:.3f}",
        flush=True,
    )
    print(
        f"  [Task5] Cond B (M6): Hybrid AUC={cond_b_res['aegis_hybrid_hol_mmd']['roc_auc']:.3f} (Flag={cond_b_res['aegis_hybrid_hol_mmd']['flag_rate']*100:.1f}%, "
        f"ID_FPR={cond_b_res['aegis_hybrid_hol_mmd']['achieved_id_fpr']*100:.1f}%) | Hol AUC={cond_b_res['aegis_holonomy']['roc_auc']:.3f} | "
        f"MMD AUC={cond_b_res['summary_mmd']['roc_auc']:.3f} (Flag={cond_b_res['summary_mmd']['flag_rate']*100:.1f}%)",
        flush=True,
    )
    print(
        f"  [Task5] Cond C (Shift): Hybrid AUC={cond_c_res['aegis_hybrid_hol_mmd']['roc_auc']:.3f} (Flag={cond_c_res['aegis_hybrid_hol_mmd']['flag_rate']*100:.1f}%, "
        f"UnflagConfWrong={cond_c_res['aegis_hybrid_hol_mmd']['unflagged_conf_wrong_95']*100:.1f}%) | "
        f"Hol AUC={cond_c_res['aegis_holonomy']['roc_auc']:.3f} | Softmax UnflagConfWrong={cond_c_res['softmax_entropy']['unflagged_conf_wrong_95']*100:.1f}%",
        flush=True,
    )

    return {
        "validation_split": {
            "mmd_ref_per_model": [int(c) for c in np.bincount(l_val_ref, minlength=K_MOD)],
            "cal_per_model": [int(c) for c in np.bincount(l_val_cal, minlength=K_MOD)],
            "hybrid_scale_source": "disjoint_val_ref_200_per_model",
            "cutoff_type": "empirical_stratified_95pct",
            "prespecified_primary_rule": "aegis_hybrid_hol_mmd",
        },
        "evidence_reference_check": ref_check,
        "cond_a_id": {
            "exact_acc": exact_acc_a,
            "softmax_acc": float(np.mean(np.argmax(ev_a["p_soft"], axis=1) == l_cond_a)),
            "softmax_brier": brier(ev_a["p_soft"], l_cond_a),
            "evidential_acc": float(np.mean(np.argmax(ev_a["p_evid"], axis=1) == l_cond_a)),
            "evidential_brier": brier(ev_a["p_evid"], l_cond_a),
            "pairwise_raw_mse": mse_raw_id,
            "aegis_hodge_mse": mse_grad_id,
            "hodge_mse_reduction_pct": float(100.0 * (mse_raw_id - mse_grad_id) / max(mse_raw_id, 1e-12)),
            "pairwise_raw_mae_unclipped": mae_raw_unclipped,
            "aegis_hodge_mae_unclipped": mae_grad_unclipped,
            "pairwise_raw_mae": mae_raw_clip,
            "aegis_hodge_mae": mae_grad_clip,
            "aegis_hodge_acc": float(np.mean(np.argmax(ev_a["p_cyc"], axis=1) == l_cond_a)),
            "aegis_hodge_brier": brier(ev_a["p_cyc"], l_cond_a),
            "aegis_escalated_acc": float(np.mean(np.argmax(p_esc, axis=1) == l_cond_a)),
            "aegis_escalated_brier": brier(p_esc, l_cond_a),
            "aegis_id_false_alarm_pct": float(100.0 * np.mean(esc_mask)),
        },
        "cond_b_m6": cond_b_res,
        "cond_c_shift": cond_c_res,
        "cond_d_fault": {
            "fault_detection_auroc": float(np.mean(fault_aucs)),
            "per_dataset_loc_acc": float(np.mean(per_ds_loc)),
            "batch_loc_acc": float(np.mean(batch_loc)),
            "batch_loc_hits": int(sum(batch_loc)),
            "acc_corrupted": float(np.mean(acc_corr)),
            "acc_recovered": float(np.mean(acc_rec)),
        },
        "cond_e_coherent_kernel": {
            "max_delta_holonomy": max_dh_coh,
            "corrupted_acc": coh_acc,
            "note": "Fixed-embedding coherent logit shift delta_r = B b leaves both H(y) and Summary-MMD invariant.",
        },
        "holonomy_distributions": {
            "id": [float(v) for v in ev_a["h_cyc"]],
            "m6": [float(v) for v in ev_b["h_cyc"]],
            "shift": [float(v) for v in ev_c["h_cyc"]],
            "thresh_95": th_h_cyc,
        },
    }


def main() -> None:
    t_total = time.perf_counter()
    out: Dict[str, Any] = {
        "device": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "blackjax_version": blackjax.__version__,
        "gate_thresholds": {
            "k_threshold": K_THRESH,
            "ess_frac_threshold": ESS_FRAC_THRESH,
            "min_ess_abs": MIN_ESS_ABS,
        },
    }
    out["tasks_1_2"] = run_tasks_1_and_2()
    out["task_3"] = run_task_3()
    out["task_4"] = run_task_4()
    out["task_5"] = run_task_5()
    out["total_wall_s"] = time.perf_counter() - t_total
    print(f"\n[DONE] Total Experiment 1 GPU wall time: {out['total_wall_s']:.1f}s", flush=True)
    print("===AEGIS_EXP1_JSON_START===", flush=True)
    print(json.dumps(out), flush=True)
    print("===AEGIS_EXP1_JSON_END===", flush=True)


if __name__ == "__main__":
    main()

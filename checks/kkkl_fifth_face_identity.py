"""Certify the fifth-degree Laurent sum before assigning its poles to sectors."""
from collections import Counter
import json
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from kkkl_degree_four_certificate import mixed_terms
from kkkl_fifth_rotation_divisor import vacuum_face
from kkkl_laurent_cert import certify


def combined_character():
    directory = Path(__file__).resolve().parent
    data = json.loads((directory/'kkkl_u3_face_sectors.json').read_text())
    return {(i-k, j-k, 5-i-j-k): c for i, j, k, c in data['vacuum_faces_and_mixed']}


def verify():
    character = combined_character()
    total = Counter(mixed_terms(4))
    for sig, weight in vacuum_face().items():
        total[sig] += 2*weight
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        binary = directory/'certificate'
        run(['g++', '-O3', Path(__file__).with_name('kkkl_laurent_cert.cc'),
             '-lgmpxx', '-lgmp', '-o', binary], check=True)
        certify(total, character, binary, directory/'identity.dat')
    print('verified mixed pair + 2 unweighted faces:', len(character), 'Laurent monomials')


if __name__ == '__main__':
    verify()

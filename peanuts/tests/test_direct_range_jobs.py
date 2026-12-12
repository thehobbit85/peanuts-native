#!/usr/bin/env python3
"""The shader split's range jobs read an archive of a direct NSP or XCI with slices, without a copy of the whole file (GitHub issue #2109: Pokémon Legends: Z-A,
built with "Load NSP / XCI directly", ended three times by Android at "Finding the shaders": the plan and each of its 61 jobs mapped the 4.4 GB arc/data.trpfs,
and such a file has no descriptor of its own, so each map first copied all of it into a temporary file).

A file here reads like nsp_romfs._NspFile (copies_on_fileno), and its fileno(), where that class makes its copy, is an error. The Trinity packs, the RE Engine PAK
entries, Koei Tecmo's IDRK entries and the Frostbite bundles read from it must be the ones a plain file's map gives. Synthetic files, no game data."""
import importlib.util
import io
import struct
import sys
import unittest
import zlib
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_damaged_game_files as base
import test_trinity_decode_isolation as packs
ss = base.ss
import frostbite
import romfs

spec = importlib.util.spec_from_file_location('frostbite_fixture', base.REPO / 'dm/gfx/tests/test_frostbite.py')
fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)


class Copied(AssertionError): pass


class Direct(io.RawIOBase):
    """A direct NSP's file as the readers see it: reads and seeks, and a fileno() that would copy the whole file"""
    copies_on_fileno = True
    def __init__(self, path): self.b = io.BytesIO(Path(path).read_bytes())
    def readable(self): return True
    def seekable(self): return True
    def seek(self, *a): return self.b.seek(*a)
    def tell(self): return self.b.tell()
    def readinto(self, m): return self.b.readinto(m)
    def fileno(self): raise Copied('fileno(): a copy of the whole file')


def direct(path, mode='r', *a, **k):
    return io.BufferedReader(Direct(path)) if 'b' in mode else open(path, mode, *a, **k)


def as_direct(): return mock.patch.multiple(ss, open=direct), mock.patch.multiple(frostbite, open=direct)


class RangeJobs(base.Trinity):
    """base.Trinity's own tests run here too, on the direct file: a damaged index ends the split with the same words"""
    def setUp(self):
        super().setUp()
        for p in as_direct(): p.start(); self.addCleanup(p.stop)

    def both(self, read):
        """What read() gives from the direct file, checked against the same read of the plain file's map"""
        got = read()
        with mock.patch.multiple(ss, open=romfs.open), mock.patch.multiple(frostbite, open=romfs.open): self.assertEqual(read(), got)
        return got

    def test_the_stand_in_refuses_a_map(self):   # else this file would prove nothing
        self.fs.write_bytes(b'x' * 64)
        with ss.open(self.fs, 'rb') as f, self.assertRaises(Copied): romfs.mmap.mmap(f.fileno(), 0, access=romfs.mmap.ACCESS_READ)

    def test_trinity_packs(self):
        b, at = packs.pack_file([(0, 3, b'abc'), (3, 4, b'ok1'), (0, 5000, b'z' * 5000)]); self.fs.write_bytes(b)
        def read():
            seen = []
            with mock.patch.multiple(ss, scan_blob=lambda d, label, out: seen.append((label, bytes(d))), oodle_ask=lambda c, n: (b'D' * n, False)):
                self.assertIsNone(ss.trinity_shaders(str(self.fs), 'arc/data.trpfs', [(at, 'arc/a.trpak')], []))
            return seen
        self.assertEqual([d for _, d in self.both(read)], [b'abc', b'DDDD', b'z' * 5000])

    def test_re_engine_pak_entries(self):
        sdf = [b'SDF\0' + bytes([k]) * 300 for k in range(3)]
        z = zlib.compressobj(9, zlib.DEFLATED, -15)
        stored = [sdf[0], z.compress(sdf[1]) + z.flush(), b'TEX\0' + bytes(60), sdf[2]]
        at = 16 + 0x30 * len(stored); ents = b''
        for k, (s, n, attr) in enumerate(zip(stored, (304, 304, 64, 304), (0, 1, 0, 0))):
            ents += struct.pack('<Qqqqqq', 0x100 + k, at, len(s), n, attr, 0); at += len(s)
        pak = Path(self.tmp.name) / 're_chunk_000.pak'
        pak.write_bytes(ss.KPKA + struct.pack('<BBHII', 4, 0, 0, len(stored), 0) + ents + b''.join(stored))
        def read():
            seen = []; jobs, taken = ss.kpka_jobs([(str(pak), 're_chunk_000.pak')], parts=2)
            self.assertEqual(taken, {str(pak)})
            with mock.patch.object(ss, 'sdf_shaders', lambda d, label: seen.append((label, bytes(d))) or []):
                for job in jobs: ss.kpka_shaders(*job, [])
            return seen
        self.assertEqual(self.both(read), [(f'/re_chunk_000.pak#{0x100 + k:016x}', sdf[i]) for i, k in enumerate((0, 1, 3))])

    def test_koei_tecmo_entries(self):   # stored, zlib in chunks, and one after padding that the reader searches past
        def entry(data, flags, n): return ss.IDRK + struct.pack('<QQQIIII', 0x30 + len(data), len(data), n, 0, 1, 2, flags) + data
        body = [b'_S2G' + bytes([k]) * 5000 for k in range(3)]
        chunks = b''.join(struct.pack('<I', len(c)) + c for c in (zlib.compress(body[1][:3000]), zlib.compress(body[1][3000:]))) + bytes(4)
        self.fs.write_bytes(ss.PDRK + struct.pack('<Q', 0x10) + entry(body[0], 0, 5004) + entry(chunks, 0x100000, 5004) + entry(b'other', 0, 5) + bytes(1 << 20) + entry(body[2], 0, 5004))
        def read():
            seen = []
            with mock.patch.object(ss, 'glslc_shaders', lambda d, label, **k: seen.append(bytes(d))): ss.idrk_shaders(str(self.fs), '/a.fdata', [])
            return seen
        self.assertEqual(self.both(read), body)

    def test_frostbite_bundles(self):
        fb = fixture.FrostbiteTests('test_resources_of_a_type'); fb.setUp(); self.addCleanup(fb.tearDown)
        root = fb.root + '/'
        files = [(str(p), p.relative_to(root).as_posix()) for p in sorted(Path(root).rglob('*')) if p.is_file()]
        def read():
            out = []; jobs, taken = ss.frostbite_jobs(files)
            self.assertEqual(len(jobs), 1); self.assertIn(jobs[0][0], taken)
            with mock.patch.multiple(ss, glslc_stage=lambda ctl, code: 'vs', check=lambda *a: ''):
                for p, r, (_, ents) in jobs: ss.frostbite_shaders(p, r, ents, out)
            return out
        (label, st, ctl, code), = self.both(read)
        self.assertTrue(label.endswith('cas_01.cas#shaders/bytecode/0001'), label)
        self.assertEqual((st, ctl, code), ('vs', fb.ctl, fb.code))

    def test_a_damaged_frostbite_item_names_its_place(self):   # offsets in the messages are the file's, as before
        d = bytes(0x40) + fixture.block(b'abc', 0x22)
        with self.assertRaisesRegex(ValueError, 'block at 0x40: codec 0x22'): frostbite.read(d, 0x40, 11, 3, None)
        with self.assertRaisesRegex(ValueError, 'item at 0x40: its 0x100 bytes run past the end'): frostbite.read(d, 0x40, 0x100, 3, None)


if __name__ == '__main__':
    unittest.main()

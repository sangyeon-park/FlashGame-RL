from pathlib import Path
import tempfile
import unittest

from runtime.snapshot import freeze_sources, source_files, source_hashes


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'checkout'
        for name,text in {'games/clop/runtime.py':'code','games/clop/assets/training.swf':'movie',
                          'games/clop/assets/native/ClopNative.exe':'exe',
                          'games/clop/assets/native/build_provenance.json':'{}',
                          'games/clop/assets/native/obj/scene.obj':'intermediate',
                          'games/clop/assets/original/scripts/Horse.as':'decompiled',
                          'games/clop/__pycache__/runtime.cpython-310.pyc':'cache',
                          'envs/clop/env.py':'env','pyproject.toml':'project'}.items():
            path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)

    def test_build_only_trees_are_excluded_but_runtime_assets_kept(self):
        files={p.relative_to(self.root).as_posix() for p in source_files(self.root)}
        self.assertEqual(files,{'games/clop/runtime.py','games/clop/assets/training.swf',
            'games/clop/assets/native/ClopNative.exe','games/clop/assets/native/build_provenance.json',
            'envs/clop/env.py','pyproject.toml'})

    def test_frozen_copy_hashes_match_checkout(self):
        frozen=freeze_sources(Path(self.temp.name)/'frozen',self.root)
        self.assertEqual(frozen,source_hashes(self.root))
        self.assertFalse((Path(self.temp.name)/'frozen/games/clop/assets/native/obj').exists())


if __name__=='__main__':
    unittest.main()

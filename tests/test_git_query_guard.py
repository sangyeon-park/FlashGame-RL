
from runtime.paths import PROJECT_ROOT, resource_path
import unittest
from runtime.git_guard import readonly_query, codex_descendant, select_excess


class GitQueryGuardTests(unittest.TestCase):
    def test_write_commands_and_unknown_global_options_are_excluded(self):
        for args in [['git','commit'],['git','-c','x=y','reset','--hard'],
                     ['git','config','x','y'],['git','push'],['git','fetch'],
                     ['git','diff','--output=changes.txt'],['git','show','--output','changes.txt'],
                     ['git','--unknown','status']]:
            self.assertFalse(readonly_query(args),args)
        self.assertTrue(readonly_query(['git','-C','D:/repo','-c','core.fsmonitor=','diff','--no-ext-diff']))
        self.assertTrue(readonly_query(['git','status','--porcelain=v1']))

    def test_user_terminal_queries_are_excluded(self):
        rows={1:dict(pid=1,parent=0,name='ChatGPT.exe'),2:dict(pid=2,parent=1,name='codex.exe'),
              3:dict(pid=3,parent=0,name='powershell.exe')}
        self.assertTrue(codex_descendant(dict(parent=2),rows))
        self.assertFalse(codex_descendant(dict(parent=3),rows))

    def test_stale_and_excess_queries_only(self):
        queries=[dict(pid=i,created=100+i) for i in range(20)]
        self.assertEqual({q['pid'] for q in select_excess(queries,120)},set(range(4)))
        self.assertEqual(len(select_excess(queries,200)),20)
        self.assertEqual(select_excess(queries[:3],103),[])

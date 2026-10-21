"""Restore the exact licensed upstream distribution; never patch its DLL/source."""
from pathlib import Path
import io,json,hashlib,urllib.request,tarfile
HERE=Path(__file__).resolve().parent
def pinned_bytes(name,data,hashes):
    """Match the recorded checkout bytes, including Git CRLF checkout policy."""
    expected=hashes.get(name)
    if expected is None:return data
    if hashlib.sha256(data).hexdigest()==expected:return data
    # GitHub archives use LF; the pinned Windows checkout may use CRLF.
    if b'\0' not in data:
        crlf=data.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
        if hashlib.sha256(crlf).hexdigest()==expected:return crlf
    raise RuntimeError('Downloaded upstream file does not match its pinned hash: '+name)

def fetch():
    evidence=json.loads((HERE/'provenance.json').read_text(encoding='utf-8-sig'))
    dest=HERE/'vendor'
    if dest.exists():
        for n,h in evidence['upstream_files'].items():
            if not (dest/n).exists() or hashlib.sha256((dest/n).read_bytes()).hexdigest()!=h:
                raise RuntimeError('Existing vendor checkout differs; preserve it before fetching: '+n)
        print('Pinned upstream files already verified');return
    def unpack(url,folder,headers_only=False):
        data=urllib.request.urlopen(url,timeout=60).read();folder.mkdir(parents=True,exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
            for item in archive.getmembers():
                if not item.isfile():continue
                rel=Path(*Path(item.name).parts[1:])
                if headers_only and rel.parts[0]!='include' and str(rel)!='LICENSE':continue
                target=(folder/rel).resolve()
                if not target.is_relative_to(folder.resolve()):raise RuntimeError('Archive path escapes vendor')
                data=archive.extractfile(item).read()
                if not headers_only:data=pinned_bytes(rel.as_posix(),data,evidence['upstream_files'])
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    unpack('https://codeload.github.com/LYiHub/QWOP_rl_training_public/tar.gz/'+evidence['commit'],dest)
    unpack('https://codeload.github.com/pybind/pybind11/tar.gz/'+evidence['pybind11_commit'],dest/'third_party/pybind11',True)
    for n,h in evidence['upstream_files'].items():assert hashlib.sha256((dest/n).read_bytes()).hexdigest()==h,n
    print('Downloaded and hash-verified the pinned licensed repository and pybind headers')
if __name__=='__main__':fetch()

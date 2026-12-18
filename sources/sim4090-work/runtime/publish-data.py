from pathlib import Path, PurePosixPath
import os
import sys

archive = Path('/shared/public/hehexie/Sim')
staging = archive / '.transfer-20261125'
if archive.resolve() != archive or staging.resolve() != staging:
    raise SystemExit('Migration roots must be direct directories')


def publish(relative):
    source = staging / relative
    destination = archive / relative
    if not os.path.lexists(source):
        if os.path.lexists(destination):
            return
        raise FileNotFoundError(source)

    if source.parent.resolve() != source.parent or destination.parent.resolve() != destination.parent:
        raise RuntimeError(f'Migration parent is a symlink: {relative}')
    if os.path.lexists(destination):
        if source.is_symlink() or destination.is_symlink() or not source.is_dir() or not destination.is_dir():
            raise FileExistsError(destination)
        for child in sorted(source.iterdir()):
            publish(relative / child.name)
        return

    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if destination.parent.resolve() != destination.parent:
        raise RuntimeError(f'Migration directory changed: {destination.parent}')
    os.rename(source, destination)


for item in sys.argv[1:]:
    relative = PurePosixPath(item)
    if relative.is_absolute() or not relative.parts or {'..', '.transfer-20261125', '.rsync-partial'} & set(relative.parts):
        raise SystemExit(f'Invalid migration path: {item!r}')
    publish(relative)
    print(f'Published {archive / relative}')

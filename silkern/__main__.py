"""``python -m silkern`` checks the backend this platform would use."""

import sys

from silkern.verify import main, main_mlx

sys.exit(main_mlx() if sys.platform == "darwin" else main())

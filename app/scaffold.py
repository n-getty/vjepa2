# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import logging
import sys

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def main(app, args, resume_preempt=False):

    logger.info(f"Running pre-training of app: {app}")
    # A dotted name is a full package path, for apps that live in a domain repo outside this one.
    import_path = f"{app}.train" if "." in app else f"app.{app}.train"
    return importlib.import_module(import_path).main(args=args, resume_preempt=resume_preempt)

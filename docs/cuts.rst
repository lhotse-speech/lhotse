Cuts
====

Overview
********

Audio cuts are one of the main Lhotse features.
Cut is a part of a recording, but it can be longer than a supervision segment, or even span multiple segments.
The regions without a supervision are just audio that we don't assume we know anything about - there may be silence,
noise, non-transcribed speech, etc.
Task-specific datasets can leverage this information to generate masks for such regions.

.. autoclass:: lhotse.cut.Cut
    :no-members:
    :no-special-members:
    :noindex:

.. autoclass:: lhotse.cut.CutSet
    :no-members:
    :no-special-members:
    :noindex:

Types of cuts
*************

There are three cut classes: :class:`~lhotse.cut.MonoCut`, :class:`~lhotse.cut.MixedCut`, and :class:`~lhotse.cut.PaddingCut` that are described below in more detail:

.. autoclass:: lhotse.cut.MonoCut
    :no-members:
    :no-special-members:
    :noindex:

.. autoclass:: lhotse.cut.MixedCut
    :no-members:
    :no-special-members:
    :noindex:


.. autoclass:: lhotse.cut.PaddingCut
    :no-members:
    :no-special-members:
    :noindex:

Audio compression in Shar
*************************

Shar accepts a requested bitrate for each Opus or MP3 audio field. Values are
in bits per second. For example, to request 24 kbps for the main recording::

    from pathlib import Path
    from lhotse import audio_backend

    output_dir = Path("dataset-shar")
    output_dir.mkdir(parents=True, exist_ok=True)
    with audio_backend("TorchcodecBackend"):
        cuts.to_shar(
            output_dir,
            fields={"recording": "opus"},
            audio_bitrate={"recording": 24000},
        )

``audio_bitrate`` also accepts custom audio field names and works with
``num_jobs > 1``. For worker processes started with ``spawn``, select the backend
with the ``LHOTSE_AUDIO_BACKEND`` environment variable before starting the export;
a backend context in the parent process does not configure those workers.

Fields omitted from ``audio_bitrate`` keep their encoder defaults. Explicit
bitrates require TorchCodec and its FFmpeg libraries, or the FFmpeg backend in
older TorchAudio releases. LibsndfileBackend and TorchaudioDefaultBackend reject
explicit bitrates. The default composite backend tries another available backend
when one cannot apply the request.

Encoders may use variable bitrate or round to a supported value. Actual file
sizes include container overhead. This option does not change Opus sampling-rate
handling or establish that a compression level preserves model accuracy.

``examples/benchmark_shar_audio_bitrate.py`` compares WAV, FLAC and Opus export
size, export time and read time on a fixed subset of a local CutSet. It checks
decoded shapes and finite samples, and resamples each output to its input rate
before measuring read completion. Use a new output directory for each run::

    python examples/benchmark_shar_audio_bitrate.py \
        --cuts cuts.jsonl.gz --output-dir benchmark --num-cuts 100 --repeats 3

The JSON report includes per-run wall time, process CPU time and package versions.
Read timings can include filesystem cache hits; the script does not measure
network storage, GPU utilization or model accuracy.

CLI
***

We provide a limited CLI to manipulate Lhotse manifests.
Some examples of how to perform manipulations in the terminal:

.. code-block:: bash

    # Reject short segments
    lhotse filter 'duration>=3.0' cuts.jsonl cuts-3s.jsonl
    # Pad short segments to 5 seconds.
    lhotse cut pad --duration 5.0 cuts-3s.jsonl cuts-5s-pad.jsonl
    # Truncate longer segments to 5 seconds.
    lhotse cut truncate --max-duration 5.0 --offset-type random cuts-5s-pad.jsonl cuts-5s.jsonl

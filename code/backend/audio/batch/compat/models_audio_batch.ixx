// Source-compatible legacy module name for the frozen GUI and callers that
// have not migrated yet. Owned by the audio layer; new backend code must import
// voc.audio.batch instead.
export module voc.models.audio_batch;
export import voc.audio.batch;

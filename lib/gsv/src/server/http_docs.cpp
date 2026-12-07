#include "server/http_docs.hpp"

#include <boost/json.hpp>

#include <initializer_list>
#include <string_view>

namespace gsv::server {
namespace {
namespace json = boost::json;

json::object operation(std::string_view summary, std::initializer_list<const char*> fields,
                       bool post, bool audio = false) {
    json::object response{{"description", audio ? "Synthesized audio" : "Success"}};
    if (audio) {
        json::object content;
        for (const auto* type : {"audio/wav", "audio/raw", "audio/ogg", "audio/aac"}) {
            content[type] = json::object{{"schema", json::object{{"type", "string"}, {"format", "binary"}}}};
        }
        response["content"] = std::move(content);
    } else {
        response["content"] = json::object{{"application/json", json::object{}}};
    }
    json::object result{{"summary", summary}, {"responses", json::object{
        {"200", std::move(response)}, {"400", json::object{{"description", "Invalid request"}}}}}};
    json::object properties;
    json::array query;
    for (const auto* field : fields) {
        std::string_view declaration(field);
        const auto delimiter = declaration.find(':');
        const auto name = declaration.substr(0, delimiter);
        const auto type = delimiter == declaration.npos ? "string" : declaration.substr(delimiter + 1);
        json::object schema;
        if (type == "stream") {
            schema["oneOf"] = json::array{json::object{{"type", "boolean"}},
                                          json::object{{"type", "integer"}, {"minimum", 0}, {"maximum", 3}}};
        } else if (type == "list") {
            schema = {{"type", "array"}, {"items", json::object{{"type", "string"}}}};
        } else {
            schema["type"] = type;
        }
        if (post) properties[name] = std::move(schema);
        else query.emplace_back(json::object{{"name", name}, {"in", "query"}, {"schema", std::move(schema)}});
    }
    if (post) {
        const json::object schema{{"type", "object"}, {"properties", std::move(properties)}};
        result["requestBody"] = json::object{{"required", true}, {"content",
            json::object{{"application/json", json::object{{"schema", schema}}}}}};
    } else {
        result["parameters"] = std::move(query);
    }
    return result;
}

}  // namespace

std::string openapi_document() {
    const auto synthesis = {
        "text", "text_lang", "ref_audio_path", "prompt_text", "prompt_lang", "aux_ref_audio_paths:list",
        "top_k:integer", "top_p:number", "temperature:number", "text_split_method", "batch_size:integer",
        "batch_threshold:number", "split_bucket:boolean", "speed_factor:number", "fragment_interval:number",
        "seed:integer", "media_type", "streaming_mode:stream", "parallel_infer:boolean", "use_cuda_graph:boolean",
        "repetition_penalty:number", "sample_steps:integer", "cfg_rate:number", "cache_dit", "dbcache_fn:integer",
        "dbcache_threshold:number", "dbcache_warmup:integer", "dbcache_downsample:integer",
        "gpt_streaming:boolean", "streaming_window_mode", "streaming_chunk_seconds:number",
        "streaming_lookahead_seconds:number", "streaming_overlap_seconds:number",
        "gpt_streaming_lookahead_seconds:number", "min_chunk_length:integer", "use_flash_attention:boolean"
    };
    const auto legacy = {
        "text", "text_language", "refer_wav_path", "prompt_text", "prompt_language", "cut_punc",
        "top_k:integer", "top_p:number", "temperature:number", "speed:number",
        "sample_steps:integer", "cfg_rate:number", "cache_dit", "dbcache_fn:integer",
        "dbcache_threshold:number", "dbcache_warmup:integer", "dbcache_downsample:integer"
    };
    const auto weights = {"gpt_model_path", "sovits_model_path", "base_path"};
    const auto reference = {"refer_wav_path", "prompt_text", "prompt_language"};
    const json::object paths{
        {"/tts", json::object{{"get", operation("Synthesize with API v2", synthesis, false, true)},
                              {"post", operation("Synthesize with API v2", synthesis, true, true)}}},
        {"/", json::object{{"get", operation("Synthesize with API v1", legacy, false, true)},
                           {"post", operation("Synthesize with API v1", legacy, true, true)}}},
        {"/set_model", json::object{{"get", operation("Switch V5 weights", weights, false)},
                                    {"post", operation("Switch V5 weights", weights, true)}}},
        {"/change_refer", json::object{{"get", operation("Set API v1 reference", reference, false)},
                                       {"post", operation("Set API v1 reference", reference, true)}}},
        {"/set_refer_audio", json::object{{"get", operation("Set reference audio", {"refer_audio_path"}, false)}}},
        {"/set_gpt_weights", json::object{{"get", operation("Switch GPT weights", {"weights_path"}, false)}}},
        {"/set_sovits_weights", json::object{{"get", operation("Switch SoVITS weights",
                                                               {"weights_path", "base_path"}, false)}}},
        {"/control", json::object{{"get", operation("Restart or exit", {"command"}, false)},
                                  {"post", operation("Restart or exit", {"command"}, true)}}}
    };
    return json::serialize(json::object{{"openapi", "3.1.0"},
        {"info", json::object{{"title", "GPT-SoVITS V5"}, {"version", "2.0.0"}}}, {"paths", paths}});
}

std::string documentation_page(bool interactive) {
    std::string html = R"HTML(<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GPT-SoVITS V5 HTTP API</title>
<style>
body{max-width:960px;margin:2rem auto;padding:0 1rem;font:16px system-ui,sans-serif;color:#222;background:#fff}
details{padding:.8rem;margin:.5rem 0;border:1px solid #ccd0d5;border-radius:.45rem}
summary{cursor:pointer} textarea,pre{box-sizing:border-box;width:100%;font-family:monospace}
pre{white-space:pre-wrap;overflow-wrap:anywhere} button{margin:.5rem 0;padding:.4rem .8rem}
</style>
<h1>GPT-SoVITS V5 HTTP API</h1>
<nav><a href="/docs">Try requests</a> · <a href="/redoc">Reference</a> · <a href="/openapi.json">OpenAPI JSON</a></nav>
<main id="operations"></main>
<script>
)HTML";
    html += interactive ? "const interactive=true;\n" : "const interactive=false;\n";
    html += R"HTML(
const operations = document.getElementById('operations');
function element(parent, tag, text) {
    const item = document.createElement(tag);
    if (text) item.textContent = text;
    parent.append(item);
    return item;
}
fetch('/openapi.json').then(response => response.json()).then(spec => {
    for (const [path, methods] of Object.entries(spec.paths)) {
        for (const [method, operation] of Object.entries(methods)) {
            const panel = element(operations, 'details');
            element(panel, 'summary', method.toUpperCase() + ' ' + path + ' · ' + operation.summary);
            const schema = operation.requestBody?.content['application/json'].schema;
            element(panel, 'pre', JSON.stringify(schema ?? operation.parameters, null, 2));
            if (!interactive) continue;
            const fields = element(panel, 'textarea', '{}');
            fields.rows = 4;
            fields.setAttribute('aria-label', 'Request parameters as JSON');
            const send = element(panel, 'button', 'Send');
            const status = element(panel, 'pre');
            send.onclick = async () => {
                try {
                    const payload = JSON.parse(fields.value);
                    const endpoint = new URL(path, location.origin);
                    const options = {method: method.toUpperCase()};
                    if (method === 'post') {
                        options.headers = {'Content-Type': 'application/json'};
                        options.body = JSON.stringify(payload);
                    } else {
                        for (const [key, value] of Object.entries(payload)) {
                            for (const item of Array.isArray(value) ? value : [value]) {
                                endpoint.searchParams.append(key, item);
                            }
                        }
                    }
                    const response = await fetch(endpoint, options);
                    if (response.headers.get('Content-Type')?.startsWith('audio/')) {
                        const audio = element(panel, 'audio');
                        audio.controls = true;
                        audio.src = URL.createObjectURL(await response.blob());
                        status.textContent = response.status;
                    } else {
                        status.textContent = response.status + ' ' + await response.text();
                    }
                } catch (error) {
                    status.textContent = error.message;
                }
            };
        }
    }
}).catch(error => element(operations, 'p', error.message));
</script></html>
)HTML";
    return html;
}

}  // namespace gsv::server

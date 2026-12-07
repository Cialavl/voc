#include "io/detail/pickle_reader.hpp"

#include <algorithm>
#include <charconv>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace rvc::io::detail {
namespace {

[[noreturn]] void fail(std::string message) {
    throw std::runtime_error(std::move(message));
}

// pickle opcode（protocol 0/2/4 中 PyTorch 用到的部分）
constexpr uint8_t kProto = 0x80;
constexpr uint8_t kFrame = 0x95;
constexpr uint8_t kStop = '.';
constexpr uint8_t kMark = '(';
constexpr uint8_t kPop = '0';
constexpr uint8_t kPopMark = '1';
constexpr uint8_t kDup = '2';
constexpr uint8_t kFloat = 'F';
constexpr uint8_t kInt = 'I';
constexpr uint8_t kLong = 'L';
constexpr uint8_t kString = 'S';
constexpr uint8_t kUnicode = 'V';
constexpr uint8_t kNone = 'N';
constexpr uint8_t kNewTrue = 0x88;
constexpr uint8_t kNewFalse = 0x89;
constexpr uint8_t kBinInt = 'J';
constexpr uint8_t kBinInt1 = 'K';
constexpr uint8_t kBinInt2 = 'M';
constexpr uint8_t kBinFloat = 'G';
constexpr uint8_t kBinString = 'T';
constexpr uint8_t kShortBinString = 'U';
constexpr uint8_t kBinBytes = 'B';
constexpr uint8_t kShortBinBytes = 'C';
constexpr uint8_t kBinBytes8 = 0x8e;
constexpr uint8_t kBinUnicode = 'X';
constexpr uint8_t kShortBinUnicode = 0x8c;
constexpr uint8_t kBinUnicode8 = 0x8d;
constexpr uint8_t kEmptyList = ']';
constexpr uint8_t kList = 'l';
constexpr uint8_t kAppend = 'a';
constexpr uint8_t kAppends = 'e';
constexpr uint8_t kEmptyTuple = ')';
constexpr uint8_t kTuple = 't';
constexpr uint8_t kTuple1 = 0x85;
constexpr uint8_t kTuple2 = 0x86;
constexpr uint8_t kTuple3 = 0x87;
constexpr uint8_t kEmptyDict = '}';
constexpr uint8_t kDict = 'd';
constexpr uint8_t kSetItem = 's';
constexpr uint8_t kSetItems = 'u';
constexpr uint8_t kBinPut = 'q';
constexpr uint8_t kBinGet = 'h';
constexpr uint8_t kLongBinPut = 'r';
constexpr uint8_t kLongBinGet = 'j';
constexpr uint8_t kMemoize = 0x94;
constexpr uint8_t kPut = 'p';
constexpr uint8_t kGet = 'g';
constexpr uint8_t kGlobal = 'c';
constexpr uint8_t kStackGlobal = 0x93;
constexpr uint8_t kNewObj = 0x81;
constexpr uint8_t kReduce = 'R';
constexpr uint8_t kBuild = 'b';
constexpr uint8_t kPersId = 'P';
constexpr uint8_t kBinPersId = 'Q';
constexpr uint8_t kLong1 = 0x8a;
constexpr uint8_t kLong4 = 0x8b;

}  // namespace

PickleReader::PickleReader(std::span<const uint8_t> data, StorageLoader loader)
    : data_(data), length_(data.size()), loader_(std::move(loader)) {}

PickleReader::PickleReader(std::istream& input, size_t length, StorageLoader loader)
    : input_(&input), length_(length), loader_(std::move(loader)) {}

void PickleReader::ensure(size_t bytes) const {
    if (bytes > length_ - pos_) {
        fail("pickle truncated at offset " + std::to_string(pos_));
    }
}

void PickleReader::read_into(void* destination, size_t length) {
    ensure(length);
    if (!length) return;
    if (input_) {
        if (!input_->read(static_cast<char*>(destination), static_cast<std::streamsize>(length)))
            fail("short pickle read at offset " + std::to_string(pos_));
    } else {
        std::memcpy(destination, data_.data() + pos_, length);
    }
    pos_ += length;
}

uint8_t PickleReader::read_u8() {
    uint8_t value;
    read_into(&value, sizeof(value));
    return value;
}

uint16_t PickleReader::read_u16() {
    uint16_t value;
    read_into(&value, sizeof(value));
    return value;
}

uint32_t PickleReader::read_u32() {
    uint32_t value = 0;
    read_into(&value, sizeof(value));
    return value;
}

uint64_t PickleReader::read_u64() {
    uint64_t value = 0;
    read_into(&value, sizeof(value));
    return value;
}

double PickleReader::read_double_be() {
    return std::bit_cast<double>(std::byteswap(read_u64()));
}

std::string PickleReader::read_bytes(size_t length) {
    ensure(length);
    std::string out(length, '\0');
    read_into(out.data(), length);
    return out;
}

std::string PickleReader::read_line() {
    std::string out;
    while (pos_ < length_) {
        const auto byte = read_u8();
        if (byte == '\n') return out;
        out.push_back(static_cast<char>(byte));
    }
    fail("pickle line not terminated");
}

int64_t PickleReader::read_long(size_t length) {
    ensure(length);
    if (!length) return 0;
    uint64_t bits = 0;
    const auto used = std::min(length, sizeof(bits));
    read_into(&bits, used);
    if (used < sizeof(bits) && (bits & (uint64_t{1} << (used * 8 - 1))))
        bits |= ~uint64_t{0} << (used * 8);
    for (size_t i = used; i < length; ++i) {
        // Pickle can append a zero sign byte to a positive unsigned seed.
        const auto extension = read_u8();
        if (extension != 0 && extension != 0xff) fail("pickle integer outside 64-bit range");
    }
    return std::bit_cast<int64_t>(bits);
}

Value PickleReader::pop() {
    if (stack_.empty()) {
        fail("pickle stack underflow");
    }
    Value value = std::move(stack_.back());
    stack_.pop_back();
    return value;
}

void PickleReader::push(Value value) {
    stack_.push_back(std::move(value));
}

std::vector<int64_t> PickleReader::int_vector(const Value& value) {
    const auto& items = value.as_sequence();
    std::vector<int64_t> out;
    out.reserve(items.size());
    for (const auto& item : items) {
        out.push_back(item.as_int());
    }
    return out;
}

void PickleReader::persistent_load(const Value& spec) {
    const auto& items = spec.as_sequence();
    if (items.size() == 4 && items[0].is_string() && items[0].as_string() == "module" && items[1].is_global()) {
        // Older torch.save files include the module name and optional source text as metadata.
        push(items[1]);
        return;
    }
    if (items.size() > 5 && !items[5].is_null()) fail("unsupported legacy storage view");
    if (items.size() < 5 || !items[0].is_string() || items[0].as_string() != "storage") {
        fail("unsupported persistent id");
    }
    const std::string& storage_class =
        items[1].is_global() ? items[1].global_name() : items[1].as_string();
    const std::string key = items[2].as_string();
    const std::string location = items[3].as_string();
    const int64_t numel = items[4].as_int();
    push(Value::tensor(loader_(storage_class, key, numel, location)));
}

Value PickleReader::reduce(Value callable, Value args) {
    if (callable.is_global()) {
        const std::string& module = callable.global_module();
        const std::string& name = callable.global_name();
        if (module == "_codecs" && name == "encode") {
            const auto& items=args.as_sequence();
            if (items.size()!=2 || !items[0].is_string() || !items[1].is_string() ||
                items[1].as_string()!="latin1") fail("expected latin1 pickle bytes");
            const auto& text=items[0].as_string();
            std::string bytes;
            for (size_t i=0;i<text.size();++i) {
                const auto lead=static_cast<uint8_t>(text[i]);
                if (lead<128) bytes.push_back(text[i]);
                else {
                    if ((lead!=0xc2 && lead!=0xc3) || i+1>=text.size()) fail("invalid latin1 code point");
                    const auto tail=static_cast<uint8_t>(text[++i]);
                    if ((tail&0xc0)!=0x80) fail("invalid UTF-8 continuation");
                    bytes.push_back(static_cast<char>(((lead&3)<<6)|(tail&63)));
                }
            }
            return Value::bytes(std::move(bytes));
        }
        if (module == "numpy" && name == "dtype") {
            const auto& items=args.as_sequence();
            if (items.empty() || !items[0].is_string()) fail("missing numpy dtype");
            return Value::tuple({Value::global("numpy","dtype"),items[0],Value::string("=")});
        }
        if ((module=="numpy.core.multiarray" || module=="numpy._core.multiarray") && name=="scalar") {
            const auto& items=args.as_sequence();
            if (items.size()!=2 || !items[0].is_tuple() || !items[1].is_bytes()) fail("invalid numpy scalar");
            const auto& dtype=items[0].as_sequence();
            if (dtype.size()!=3 || !dtype[0].is_global() || dtype[0].global_module()!="numpy" ||
                dtype[0].global_name()!="dtype") fail("invalid numpy scalar dtype");
            auto bytes=items[1].as_bytes();
            const auto& order=dtype[2].as_string();
            if (order!="=" && order!="<" && order!=">") fail("unsupported numpy scalar byte order");
            if ((order=="<" && std::endian::native==std::endian::big) ||
                (order==">" && std::endian::native==std::endian::little)) std::ranges::reverse(bytes);
            if (dtype[1].as_string()=="f8" && bytes.size()==8) {
                double value; std::memcpy(&value,bytes.data(),sizeof(value)); return Value::real(value);
            }
            if (dtype[1].as_string()=="f4" && bytes.size()==4) {
                float value; std::memcpy(&value,bytes.data(),sizeof(value)); return Value::real(value);
            }
            fail("unsupported numpy scalar dtype or size");
        }
        if (module == "fractions" && name == "Fraction") {
            const auto& items = args.as_sequence();
            int64_t numerator{}, denominator{1};
            const auto parse = [](std::string_view part, int64_t& value) {
                if (part.empty()) fail("empty Fraction component");
                const auto [end, error] = std::from_chars(part.data(), part.data() + part.size(), value);
                if (error != std::errc{} || end != part.data() + part.size()) fail("invalid Fraction metadata");
            };
            if (items.size() == 2 && items[0].is_int() && items[1].is_int()) {
                numerator = items[0].as_int();
                denominator = items[1].as_int();
            } else if (items.size() == 1 && items[0].is_string()) {
                const std::string_view fraction = items[0].as_string();
                const auto slash = fraction.find('/');
                parse(fraction.substr(0, slash), numerator);
                if (slash != fraction.npos) parse(fraction.substr(slash + 1), denominator);
            } else fail("invalid Fraction metadata");
            if (!denominator) fail("zero Fraction denominator");
            return Value::real(static_cast<double>(numerator) / denominator);
        }
        if (module == "torch.jit._pickle" && name == "restore_type_tag") {
            const auto& items = args.as_sequence();
            if (items.size() != 2 || !items[1].is_string()) fail("bad TorchScript type-tag args");
            return items[0];
        }
        if (name == "_rebuild_tensor_v2" || name == "_rebuild_tensor") {
            const auto& items = args.as_sequence();
            if (items.size() < 4) {
                fail("bad tensor rebuild args");
            }
            const auto& storage = items[0].as_tensor();
            const int64_t storage_offset = items[1].as_int();
            const auto sizes = int_vector(items[2]);
            const auto strides = int_vector(items[3]);
            return Value::tensor(storage.as_strided(sizes, strides, storage_offset));
        }
        if (name == "_rebuild_parameter" || name == "_rebuild_parameter_with_state") {
            return args.as_sequence().at(0);
        }
        if (module == "collections" && name == "OrderedDict") {
            Value dict = Value::dict();
            if (args.is_sequence()) {
                for (const auto& entry : args.as_sequence()) {
                    if (entry.is_sequence() && entry.as_sequence().size() == 2) {
                        dict.set(entry.as_sequence()[0], entry.as_sequence()[1]);
                    }
                }
            }
            return dict;
        }
        if (module == "collections" && name == "defaultdict") {
            const auto& items = args.as_sequence();
            if (items.size() > 1 || (!items.empty() && !items.front().is_global()))
                fail("invalid defaultdict metadata");
            return Value::dict();
        }
        if (name == "_rebuild_from_type_v2") {
            const auto& items = args.as_sequence();
            if (items.size() >= 3) {
                return reduce(items[0], items[2]);
            }
        }
        if (module == "torch.torch_version" && name == "TorchVersion") {
            const auto& items = args.as_sequence();
            if (items.size() != 1 || !items.front().is_string()) fail("invalid TorchVersion metadata");
            return items.front();
        }
        if (module == "torch" && name == "Size") {
            return Value::tuple(args.as_sequence());
        }
        if ((module == "__builtin__" || module == "builtins") && name == "set") {
            const auto& values = args.as_sequence();
            if (values.empty()) return Value::list({});
            if (values.size() == 1 && values.front().is_sequence())
                return Value::list(values.front().as_sequence());
            fail("invalid set metadata");
        }
        if (module == "pathlib" && (name == "Path" || name == "WindowsPath" || name == "PosixPath" ||
            name == "PureWindowsPath" || name == "PurePosixPath")) {
            // Lightning stores its experiment directory in hyper_parameters.
            // Preserve the serialized components as data without resolving the path.
            return Value::tuple(args.as_sequence());
        }
        fail("unsupported reduce callable: " + module + "." + name);
    }
    if (callable.is_string()) {
        fail("unsupported reduce callable string: " + callable.as_string());
    }
    fail("unsupported reduce callable kind");
}

Value PickleReader::load() {
    while (pos_ < length_) {
        const uint8_t opcode = read_u8();
        switch (opcode) {
            case kProto:
                (void)read_u8();
                break;
            case kFrame:
                (void)read_u64();
                break;
            case kStop:
                return pop();
            case kMark:
                marks_.push_back(stack_.size());
                break;
            case kPop:
                (void)pop();
                break;
            case kPopMark: {
                if (marks_.empty()) fail("POP_MARK without MARK");
                const size_t mark = marks_.back();
                marks_.pop_back();
                stack_.resize(mark);
                break;
            }
            case kDup:
                push(stack_.back());
                break;
            case kFloat:
                push(Value::real(std::stod(read_line())));
                break;
            case kInt:
                push(Value::integer(std::stoll(read_line())));
                break;
            case kLong: {
                std::string text = read_line();
                if (!text.empty() && (text.back() == 'L' || text.back() == 'l')) {
                    text.pop_back();
                }
                push(Value::integer(std::stoll(text)));
                break;
            }
            case kString:
            case kUnicode: {
                std::string text = read_line();
                if (text.size() >= 2 && (text.front() == '\'' || text.front() == '"') &&
                    text.back() == text.front()) {
                    text = text.substr(1, text.size() - 2);
                }
                push(Value::string(std::move(text)));
                break;
            }
            case kNone:
                push(Value::null());
                break;
            case kNewTrue:
                push(Value::boolean(true));
                break;
            case kNewFalse:
                push(Value::boolean(false));
                break;
            case kBinInt: {
                const auto raw = static_cast<int32_t>(read_u32());
                push(Value::integer(raw));
                break;
            }
            case kBinInt1:
                push(Value::integer(read_u8()));
                break;
            case kBinInt2:
                push(Value::integer(read_u16()));
                break;
            case kBinFloat:
                push(Value::real(read_double_be()));
                break;
            case kBinString:
                push(Value::bytes(read_bytes(read_u32())));
                break;
            case kShortBinString:
                push(Value::bytes(read_bytes(read_u8())));
                break;
            case kBinBytes:
                push(Value::bytes(read_bytes(read_u32())));
                break;
            case kShortBinBytes:
                push(Value::bytes(read_bytes(read_u8())));
                break;
            case kBinBytes8:
                push(Value::bytes(read_bytes(static_cast<size_t>(read_u64()))));
                break;
            case kBinUnicode:
                push(Value::string(read_bytes(read_u32())));
                break;
            case kShortBinUnicode:
                push(Value::string(read_bytes(read_u8())));
                break;
            case kBinUnicode8:
                push(Value::string(read_bytes(static_cast<size_t>(read_u64()))));
                break;
            case kEmptyList:
                push(Value::list({}));
                break;
            case kEmptyTuple:
                push(Value::tuple({}));
                break;
            case kTuple1:
            case kTuple2:
            case kTuple3: {
                const int count = opcode == kTuple1 ? 1 : (opcode == kTuple2 ? 2 : 3);
                std::vector<Value> items;
                items.reserve(static_cast<size_t>(count));
                for (int i = 0; i < count; ++i) {
                    items.push_back(pop());
                }
                std::reverse(items.begin(), items.end());
                push(Value::tuple(std::move(items)));
                break;
            }
            case kEmptyDict:
                push(Value::dict());
                break;
            case kList:
            case kTuple: {
                if (marks_.empty()) fail("LIST/TUPLE without MARK");
                const size_t mark = marks_.back();
                marks_.pop_back();
                std::vector<Value> items(stack_.begin() + static_cast<std::ptrdiff_t>(mark),
                                         stack_.end());
                stack_.resize(mark);
                push(opcode == kList ? Value::list(std::move(items))
                                     : Value::tuple(std::move(items)));
                break;
            }
            case kDict: {
                if (marks_.empty()) fail("DICT without MARK");
                const size_t mark = marks_.back();
                marks_.pop_back();
                Value dict = Value::dict();
                for (size_t i = mark; i + 1 < stack_.size(); i += 2) {
                    dict.set(std::move(stack_[i]), std::move(stack_[i + 1]));
                }
                stack_.resize(mark);
                push(std::move(dict));
                break;
            }
            case kAppend: {
                Value item = pop();
                if (stack_.empty()) fail("APPEND without list");
                stack_.back().append(std::move(item));
                break;
            }
            case kAppends: {
                if (marks_.empty()) fail("APPENDS without MARK");
                const size_t mark = marks_.back();
                marks_.pop_back();
                if (mark == 0) fail("APPENDS without list");
                Value& list = stack_[mark - 1];
                for (size_t i = mark; i < stack_.size(); ++i) {
                    list.append(std::move(stack_[i]));
                }
                stack_.resize(mark);
                break;
            }
            case kSetItem: {
                Value item = pop();
                Value key = pop();
                if (stack_.empty()) fail("SETITEM without dict");
                stack_.back().set(std::move(key), std::move(item));
                break;
            }
            case kSetItems: {
                if (marks_.empty()) fail("SETITEMS without MARK");
                const size_t mark = marks_.back();
                marks_.pop_back();
                if (mark == 0) fail("SETITEMS without dict");
                Value& dict = stack_[mark - 1];
                for (size_t i = mark; i + 1 < stack_.size(); i += 2) {
                    dict.set(std::move(stack_[i]), std::move(stack_[i + 1]));
                }
                stack_.resize(mark);
                break;
            }
            case kBinPut:
            case kLongBinPut: {
                const int64_t index = opcode == kBinPut ? read_u8() : read_u32();
                if (index < 0) fail("negative memo index");
                if (memo_.size() <= static_cast<size_t>(index)) {
                    memo_.resize(static_cast<size_t>(index) + 1);
                }
                memo_[static_cast<size_t>(index)] = stack_.back();
                break;
            }
            case kBinGet:
            case kLongBinGet: {
                const int64_t index = opcode == kBinGet ? read_u8() : read_u32();
                if (index < 0 || static_cast<size_t>(index) >= memo_.size()) {
                    fail("memo index out of range");
                }
                push(memo_[static_cast<size_t>(index)]);
                break;
            }
            case kMemoize:
                memo_.push_back(stack_.back());
                break;
            case kPut: {
                const int64_t index = std::stoll(read_line());
                if (index < 0) fail("negative memo index");
                if (memo_.size() <= static_cast<size_t>(index)) {
                    memo_.resize(static_cast<size_t>(index) + 1);
                }
                memo_[static_cast<size_t>(index)] = stack_.back();
                break;
            }
            case kGet: {
                const int64_t index = std::stoll(read_line());
                if (index < 0 || static_cast<size_t>(index) >= memo_.size()) {
                    fail("memo index out of range");
                }
                push(memo_[static_cast<size_t>(index)]);
                break;
            }
            case kGlobal: {
                const std::string module = read_line();
                const std::string name = read_line();
                push(Value::global(module, name));
                break;
            }
            case kStackGlobal: {
                Value name = pop();
                Value module = pop();
                push(Value::global(module.as_string(), name.as_string()));
                break;
            }
            case kNewObj: {
                Value args = pop();
                Value cls = pop();
                // Apollo archives also store an OmegaConf training configuration.
                // Keep node references opaque. The weights live in a separate dictionary.
                if (cls.is_global() && args.is_tuple() && args.as_sequence().empty() &&
                    ((cls.global_module() == "omegaconf.dictconfig" && cls.global_name() == "DictConfig") ||
                     (cls.global_module() == "omegaconf.listconfig" && cls.global_name() == "ListConfig") ||
                     (cls.global_module() == "omegaconf.nodes" && cls.global_name() == "AnyNode") ||
                     (cls.global_module() == "omegaconf.base" &&
                      (cls.global_name() == "ContainerMetadata" || cls.global_name() == "Metadata")))) {
                    push(std::move(cls));
                    break;
                }
                // GPT-SoVITS stores training settings as HParams instances. No Python code runs.
                if (cls.is_global() && args.is_tuple() && args.as_sequence().empty() &&
                    ((cls.global_name() == "HParams" &&
                      (cls.global_module() == "utils" || cls.global_module() == "GPT_SoVITS.utils")) ||
                     (cls.global_name() == "_DimRange" && cls.global_module() == "torch._dynamo.decorators"))) {
                    push(std::move(cls));
                    break;
                }
                push(reduce(std::move(cls), std::move(args)));
                break;
            }
            case kReduce: {
                Value args = pop();
                Value callable = pop();
                push(reduce(std::move(callable), std::move(args)));
                break;
            }
            case kBuild: {
                Value state = pop();
                if (!stack_.empty() && stack_.back().is_tuple()) {
                    auto& dtype=stack_.back().as_sequence_mut();
                    if (dtype.size()==3 && dtype[0].is_global() && dtype[0].global_module()=="numpy" &&
                        dtype[0].global_name()=="dtype") {
                        if (!state.is_tuple() || state.as_sequence().size()<2 || !state.as_sequence()[1].is_string())
                            fail("invalid numpy dtype state");
                        dtype[2]=state.as_sequence()[1];
                    }
                }
                if (!stack_.empty() && stack_.back().is_global() &&
                    (stack_.back().global_name() == "HParams" || stack_.back().global_name() == "_DimRange") &&
                    state.is_dict()) {
                    stack_.back() = std::move(state);
                }
                break;
            }
            case kPersId:
                fail("text persistent ids are not supported");
            case kBinPersId: {
                Value spec = pop();
                persistent_load(spec);
                break;
            }
            case kLong1: {
                push(Value::integer(read_long(read_u8())));
                break;
            }
            case kLong4: {
                push(Value::integer(read_long(read_u32())));
                break;
            }
            default:
                fail("unsupported pickle opcode 0x" +
                     std::string(1, "0123456789abcdefghijklmnopqrstuvwxyz"[opcode >> 4]) +
                     std::string(1, "0123456789abcdef"[opcode & 0xF]));
        }
    }
    fail("pickle ended without STOP");
}

}  // namespace rvc::io::detail

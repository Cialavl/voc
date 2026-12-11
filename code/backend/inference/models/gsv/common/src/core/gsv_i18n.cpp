module;

#include <windows.h>
#include <cstdlib>

module gsv.inference;
import std;
import gsv;

extern "C++" {
namespace gsv::i18n {
namespace {

#include "gsv_i18n_data.inc"

// Controls specific to the native desktop. Locale order follows the source catalogs.
constexpr Translation desktop_terms[]{
#include "gsv_desktop_terms.inc"
    {"v5turbo（4 步，快）", {"v5turbo (4 steps, fast)","v5turbo (4 pasos, rápido)","v5turbo (4 étapes, rapide)","v5turbo (4 passi, veloce)","v5turbo（4ステップ、高速）","v5turbo (4단계, 고속)","v5turbo (4 passos, rápido)","v5turbo (4 шага, быстро)","v5turbo (4 adım, hızlı)","v5turbo（4 步，快）","v5turbo（4 步，快速）","v5turbo（4 步，快）","v5turbo（4 步，快速）"}},
    {"v5dev（32 步，质量）", {"v5dev (32 steps, high quality)","v5dev (32 pasos, alta calidad)","v5dev (32 étapes, haute qualité)","v5dev (32 passi, alta qualità)","v5dev（32ステップ、高品質）","v5dev (32단계, 고품질)","v5dev (32 passos, alta qualidade)","v5dev (32 шага, высокое качество)","v5dev (32 adım, yüksek kalite)","v5dev（32 步，质量）","v5dev（32 步，高品質）","v5dev（32 步，质量）","v5dev（32 步，高品質）"}},
    {"LoRA 底模", {"LoRA base model","Modelo base de LoRA","Modèle de base LoRA","Modello base LoRA","LoRA のベースモデル","LoRA 기본 모델","Modelo base de LoRA","Базовая модель LoRA","LoRA temel modeli","LoRA 底模","LoRA 基礎模型","LoRA 底模","LoRA 基礎模型"}},
    {"CUDA（需 GPU 构建）", {"CUDA (GPU build required)","CUDA (requiere la versión GPU)","CUDA (version GPU requise)","CUDA (richiede la versione GPU)","CUDA（GPU 版が必要）","CUDA (GPU 빌드 필요)","CUDA (requer a versão GPU)","CUDA (нужна сборка для GPU)","CUDA (GPU sürümü gerekir)","CUDA（需 GPU 构建）","CUDA（需 GPU 版本）","CUDA（需 GPU 构建）","CUDA（需 GPU 版本）"}},
    {"跟随待合成文本", {"Use synthesis language","Usar el idioma de síntesis","Utiliser la langue de synthèse","Usa la lingua di sintesi","合成言語に合わせる","합성 언어 사용","Usar o idioma de síntese","Как у текста для синтеза","Sentez dilini kullan","跟随待合成文本","跟隨待合成文字","跟随待合成文本","跟隨待合成文字"}},
    {"半精度 fp16", {"Half precision (FP16)","Media precisión (FP16)","Demi-précision (FP16)","Mezza precisione (FP16)","半精度（FP16）","반정밀도 (FP16)","Meia precisão (FP16)","Половинная точность (FP16)","Yarı hassasiyet (FP16)","半精度 fp16","半精度 FP16","半精度 fp16","半精度 FP16"}},
    {"off（默认，关闭）", {"Off (default)","Desactivado (predeterminado)","Désactivé (par défaut)","Disattivato (predefinito)","オフ（既定）","끄기 (기본값)","Desativado (padrão)","Выкл. (по умолчанию)","Kapalı (varsayılan)","off（默认，关闭）","關閉（預設）","off（默认，关闭）","關閉（預設）"}},
    {"auto（v5dev ≥16 步选 F8）", {"Auto (F8 for v5dev at ≥16 steps)","Auto (F8 en v5dev con ≥16 pasos)","Auto (F8 pour v5dev à partir de 16 étapes)","Auto (F8 per v5dev da 16 passi)","自動（v5dev で16ステップ以上なら F8）","자동 (v5dev 16단계 이상이면 F8)","Auto (F8 em v5dev a partir de 16 passos)","Авто (F8 для v5dev при ≥16 шагах)","Otomatik (v5dev için ≥16 adımda F8)","auto（v5dev ≥16 步选 F8）","自動（v5dev ≥16 步選 F8）","auto（v5dev ≥16 步选 F8）","自動（v5dev ≥16 步選 F8）"}},
    {"auto（CUDA 满足官方规则才开）", {"Auto (on for eligible CUDA devices)","Auto (solo en dispositivos CUDA compatibles)","Auto (si le périphérique CUDA le permet)","Auto (solo su dispositivi CUDA idonei)","自動（条件を満たす CUDA のみ）","자동 (조건에 맞는 CUDA 장치만)","Auto (em dispositivos CUDA compatíveis)","Авто (на подходящих устройствах CUDA)","Otomatik (uygun CUDA aygıtlarında)","auto（CUDA 满足官方规则才开）","自動（CUDA 符合條件時開啟）","auto（CUDA 满足官方规则才开）","自動（CUDA 符合條件時開啟）"}},
    {"on（强制 CUDA half）", {"On (force CUDA FP16)","Activado (forzar CUDA FP16)","Activé (forcer CUDA FP16)","Attivato (forza CUDA FP16)","オン（CUDA FP16 に固定）","켜기 (CUDA FP16 강제)","Ativado (forçar CUDA FP16)","Вкл. (принудительно CUDA FP16)","Açık (CUDA FP16 kullan)","on（强制 CUDA half）","開啟（強制 CUDA FP16）","on（强制 CUDA half）","開啟（強制 CUDA FP16）"}},
    {"off（强制 fp32）", {"Off (force FP32)","Desactivado (forzar FP32)","Désactivé (forcer FP32)","Disattivato (forza FP32)","オフ（FP32 に固定）","끄기 (FP32 강제)","Desativado (forçar FP32)","Выкл. (принудительно FP32)","Kapalı (FP32 kullan)","off（强制 fp32）","關閉（強制 FP32）","off（强制 fp32）","關閉（強制 FP32）"}},
    {"模型目录（v5turbo / v5dev）", {"Model directory (v5turbo / v5dev)","Directorio de modelos (v5turbo / v5dev)","Dossier des modèles (v5turbo / v5dev)","Cartella dei modelli (v5turbo / v5dev)","モデルフォルダー（v5turbo / v5dev）","모델 폴더 (v5turbo / v5dev)","Pasta dos modelos (v5turbo / v5dev)","Каталог моделей (v5turbo / v5dev)","Model dizini (v5turbo / v5dev)","模型目录（v5turbo / v5dev）","模型目錄（v5turbo / v5dev）","模型目录（v5turbo / v5dev）","模型目錄（v5turbo / v5dev）"}},
    {"进阶（官方 TTS.run / WebUI 参数）", {"Advanced TTS.run / WebUI parameters","Parámetros avanzados de TTS.run / WebUI","Paramètres avancés de TTS.run / WebUI","Parametri avanzati di TTS.run / WebUI","詳細設定（TTS.run / WebUI）","고급 TTS.run / WebUI 매개변수","Parâmetros avançados de TTS.run / WebUI","Расширенные параметры TTS.run / WebUI","Gelişmiş TTS.run / WebUI ayarları","进阶（官方 TTS.run / WebUI 参数）","進階（官方 TTS.run / WebUI 參數）","进阶（官方 TTS.run / WebUI 参数）","進階（官方 TTS.run / WebUI 參數）"}},
    {"逐段返回", {"Return each segment","Devolver cada segmento","Renvoyer chaque segment","Restituisci ogni segmento","区間ごとに返す","구간별 반환","Retornar cada segmento","Возвращать каждый фрагмент","Her bölümü ayrı döndür","逐段返回","逐段傳回","逐段返回","逐段傳回"}},
    {"语义流式", {"Stream semantic tokens","Transmitir tokens semánticos","Diffuser les tokens sémantiques","Trasmetti i token semantici","意味トークンをストリーミング","의미 토큰 스트리밍","Transmitir tokens semânticos","Поток семантических токенов","Anlamsal belirteçleri akışla ilet","语义流式","語義串流","语义流式","語義串流"}},
    {"合成状态", {"Synthesis status","Estado de síntesis","État de la synthèse","Stato della sintesi","合成状況","합성 상태","Estado da síntese","Состояние синтеза","Sentez durumu","合成状态","合成狀態","合成状态","合成狀態"}},
    {"生成中…", {"Generating…","Generando…","Génération en cours…","Generazione in corso…","生成中…","생성 중…","Gerando…","Генерация…","Üretiliyor…","生成中…","產生中…","生成中…","產生中…"}},
    {"生成完成后显示波形", {"The waveform appears after synthesis","La forma de onda aparece al terminar","La forme d’onde apparaît après la synthèse","La forma d’onda appare dopo la sintesi","合成後に波形を表示します","합성이 끝나면 파형이 표시됩니다","A forma de onda aparece após a síntese","После синтеза появится осциллограмма","Dalga biçimi sentezden sonra görünür","生成完成后显示波形","合成完成後顯示波形","生成完成后显示波形","合成完成後顯示波形"}},
    {"停止试听", {"Stop playback","Detener reproducción","Arrêter la lecture","Interrompi la riproduzione","再生を停止","재생 중지","Parar reprodução","Остановить воспроизведение","Çalmayı durdur","停止试听","停止試聽","停止试听","停止試聽"}},
    {"无法播放结果文件", {"Could not play the output file","No se pudo reproducir el archivo de salida","Impossible de lire le fichier de sortie","Impossibile riprodurre il file di uscita","出力ファイルを再生できません","출력 파일을 재생할 수 없습니다","Não foi possível reproduzir o arquivo de saída","Не удалось воспроизвести выходной файл","Çıktı dosyası çalınamadı","无法播放结果文件","無法播放結果檔案","无法播放结果文件","無法播放結果檔案"}},
    {"还没有可试听的结果", {"No result is available to play yet","Aún no hay resultados para reproducir","Aucun résultat à écouter pour le moment","Nessun risultato da ascoltare","再生できる結果がまだありません","아직 재생할 결과가 없습니다","Ainda não há resultados para ouvir","Пока нечего прослушать","Henüz çalınabilecek sonuç yok","还没有可试听的结果","還沒有可試聽的結果","还没有可试听的结果","還沒有可試聽的結果"}},
    {"GSV 模型目录已更新", {"GSV model directory updated","Directorio de modelos GSV actualizado","Dossier des modèles GSV mis à jour","Cartella dei modelli GSV aggiornata","GSV のモデルフォルダーを更新しました","GSV 모델 폴더를 변경했습니다","Pasta dos modelos GSV atualizada","Каталог моделей GSV обновлён","GSV model dizini güncellendi","GSV 模型目录已更新","GSV 模型目錄已更新","GSV 模型目录已更新","GSV 模型目錄已更新"}},
    {"取消", {"Cancel","Cancelar","Annuler","Annulla","キャンセル","취소","Cancelar","Отмена","İptal","取消","取消","取消","取消"}},
    {"设备", {"Device","Dispositivo","Périphérique","Dispositivo","デバイス","장치","Dispositivo","Устройство","Aygıt","设备","裝置","设备","裝置"}},
    {"清空", {"Clear","Vaciar","Effacer","Svuota","クリア","지우기","Limpar","Очистить","Temizle","清空","清空","清空","清空"}},
    {"清除", {"Clear","Borrar","Effacer","Cancella","クリア","지우기","Limpar","Очистить","Temizle","清除","清除","清除","清除"}},
    {"默认", {"Default","Predeterminado","Par défaut","Predefinito","既定","기본값","Padrão","По умолчанию","Varsayılan","默认","預設","默认","預設"}},
    {"自动", {"Auto","Automático","Auto","Automatico","自動","자동","Automático","Авто","Otomatik","自动","自動","自动","自動"}},
    {"独立窗口", {"Open in window","Abrir en otra ventana","Ouvrir dans une fenêtre","Apri in una finestra","別ウィンドウで開く","새 창에서 열기","Abrir em outra janela","Открыть в окне","Ayrı pencerede aç","独立窗口","獨立視窗","独立窗口","獨立視窗"}},
    {"步数", {"Steps","Pasos","Étapes","Passi","ステップ数","스텝 수","Passos","Шаги","Adım sayısı","步数","步數","步数","步數"}},
    {"版本", {"Version","Versión","Version","Versione","バージョン","버전","Versão","Версия","Sürüm","版本","版本","版本","版本"}},
    {"开始训练", {"Start training","Iniciar entrenamiento","Lancer l’entraînement","Avvia addestramento","学習を開始","학습 시작","Iniciar treinamento","Начать обучение","Eğitimi başlat","开始训练","開始訓練","开始训练","開始訓練"}},
    {"开始准备", {"Prepare dataset","Preparar conjunto de datos","Préparer les données","Prepara il dataset","データセットを準備","데이터셋 준비","Preparar conjunto de dados","Подготовить набор данных","Veri kümesini hazırla","开始准备","準備資料集","开始准备","準備資料集"}},
    {"正在取消", {"Cancelling","Cancelando","Annulation en cours","Annullamento in corso","キャンセル中","취소 중","Cancelando","Отмена…","İptal ediliyor","正在取消","正在取消","正在取消","正在取消"}},
    {"已取消", {"Cancelled","Cancelado","Annulé","Annullato","キャンセル済み","취소됨","Cancelado","Отменено","İptal edildi","已取消","已取消","已取消","已取消"}},
    {"待命", {"Ready","Listo","Prêt","Pronto","待機中","대기 중","Pronto","Готово","Hazır","待命","就緒","待命","就緒"}},
    {"阈值", {"Threshold","Umbral","Seuil","Soglia","しきい値","임곗값","Limiar","Порог","Eşik","阈值","閾值","阈值","閾值"}},
    {"试听结果", {"Play result","Escuchar resultado","Écouter le résultat","Ascolta il risultato","結果を再生","결과 듣기","Ouvir resultado","Прослушать результат","Sonucu dinle","试听结果","試聽結果","试听结果","試聽結果"}},
    {"打开输出目录", {"Open output folder","Abrir carpeta de salida","Ouvrir le dossier de sortie","Apri cartella di uscita","出力フォルダーを開く","출력 폴더 열기","Abrir pasta de saída","Открыть папку результата","Çıktı klasörünü aç","打开输出目录","開啟輸出資料夾","打开输出目录","開啟輸出資料夾"}},
};

std::size_t language_index(std::string_view language) {
    const auto found = std::find(languages.begin(), languages.end(), language);
    return found == languages.end() ? 0 : static_cast<std::size_t>(found-languages.begin());
}

std::string system_language() {
    wchar_t name[LOCALE_NAME_MAX_LENGTH]{};
    if (!GetUserDefaultLocaleName(name, LOCALE_NAME_MAX_LENGTH)) return "en_US";
    std::string result;
    for (auto p = name; *p; ++p) result.push_back(*p == L'-' ? '_' : static_cast<char>(*p));
    return result;
}

}

std::string_view gsv_ui_language() {
    static const auto selected = [] {
        const char* requested = std::getenv("language");
        return language_index(requested && std::string_view(requested) != "Auto"
                              ? std::string(requested) : system_language());
    }();
    return languages[selected];
}

const char* gsv_translation(std::string_view language, const char* source_key) {
    const std::string_view key(source_key);
    const auto row = std::lower_bound(std::begin(translations), std::end(translations), key,
        [](const Translation& item, std::string_view value) { return item.key < value; });
    return row != std::end(translations) && row->key == key ? row->text[language_index(language)] : source_key;
}

const char* gsv_caption(const char* native_caption, const char* source_key) {
    const auto language = gsv_ui_language();
    if (language == "zh_CN") return native_caption;
    if (source_key) return gsv_translation(language, source_key);
    const auto found = std::find_if(std::begin(desktop_terms), std::end(desktop_terms),
        [&](const Translation& term) { return term.key == native_caption; });
    return found == std::end(desktop_terms) ? gsv_translation(language, native_caption) : found->text[language_index(language)];
}

}
} // extern "C++"

export module voc.gui.annotation_window;
import std;
import gsv.training.data;

export namespace voc::ui {
// The editing session and its native message queue live on the same lane.
bool exercise_annotation_window();
void show_annotation_window(gsv::train::AnnotationWindowModel model, std::size_t start,
                            std::size_t page_size, std::stop_token stop);
}

#include <iostream>
#include <iterator>
#include <string>
#include <cstdio>
#include <unordered_set>
#include <QApplication>
#include <QLocalServer>
#include <QLocalSocket>
#include <QLockFile>
#include <QUuid>
#include <QMessageBox>
#include <QStyleFactory>
#include <QStandardPaths>
#include <QFileInfo>
#include <QFileOpenEvent>
#include <QDir>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonDocument>
#include <QTimer>
#include "mapping/atlas.hpp"
#include "mainwindow.h"
#include "fiber_data_hub.hpp"
#include "console.h"
#include "ai_agent.hpp"
#ifndef QT6_PATCH
#include <QTextCodec>
#else
#include <QStringDecoder>
#endif

std::string device_content_file,topup_param_file;
std::vector<std::string> template_name_list;
std::vector<std::filesystem::path> qa_template_list,iso_template_list,t1w_template_list,t2w_template_list,wm_template_list,fib_template_list,tract_template_list;
std::vector<std::vector<std::string> > unet_http,unet_desc,unet_names;
std::vector<std::string> model_http;
QString ai_project_dir;

class CustomSliceModel;
std::vector<std::shared_ptr<CustomSliceModel> > other_slices;

size_t match_volume(tipl::const_pointer_image<3,unsigned char> mask,tipl::vector<3> vs)
{
    if(mask.empty())
        return 0;

    // quick check for human young adult scan
    if(mask.depth() > 5 && vs[0] >= 1.0f &&
       mask.width()*vs[0] > 100 && mask.height()*vs[1] > 130)
        return 0;

    size_t max_axial_volume = 0;
    for(size_t z = 0;z < mask.depth();++z)
    {
        auto I = mask.slice_at(z);
        size_t count = std::count_if(I.begin(),I.end(),[](unsigned char v){return v > 0;});
        if(count > max_axial_volume)
            max_axial_volume = count;
    }
    if(max_axial_volume == 0 || vs[0] <= 0.0f || vs[1] <= 0.0f)
        return 0;
    float cur_volume = max_axial_volume*vs[0]*vs[1];
    // chimpanzee overlaps human-neonate in 2D axial area; select explicitly via --template=chimpanzee
    const std::pair<const char*,float> template_volume[] = {
        {"human",22086.2f},{"human-neonate",8047.0f},{"rhesus",3556.0f},{"marmoset",646.72f},{"rat",367.44f},{"mouse",111.75f}};

    const char* best_template_name = template_volume[0].first;
    float best_dif = std::fabs(std::log(template_volume[0].second/cur_volume));
    for(size_t i = 1;i < std::size(template_volume);++i)
    {
        float cur_dif = std::fabs(std::log(template_volume[i].second/cur_volume));
        if(cur_dif < best_dif)
        {
            best_dif = cur_dif;
            best_template_name = template_volume[i].first;
        }
    }
    tipl::out() << "match slice volume: " << cur_volume << " → " << best_template_name;
    for(size_t i = 0;i < template_name_list.size();++i)
        if(template_name_list[i] == best_template_name)
            return i;
    return 0;
}

QImage read_qimage(QString filename,std::string& error)
{
    QImageReader im(filename);
    if(!im.canRead())
    {
        error = im.errorString().toStdString();
        tipl::out() << error;
        return QImage();
    }
    tipl::out() << "open " << filename.toStdString();
    tipl::out() << "size:" << im.size().width() << " " << im.size().height();
#ifdef QT6_PATCH
    im.setAllocationLimit(0);
#endif
    im.setClipRect(QRect(0,0,im.size().width(),im.size().height()));
    QImage in = im.read();
    if(in.isNull())
    {
        error = im.errorString().toStdString();
        tipl::out() << error;
        return QImage();
    }
    return in;
}

tipl::color_image read_color_image(const std::string& filename,std::string& error)
{
    tipl::color_image I;
    auto qimage = read_qimage(filename.c_str(),error);
    if(qimage.isNull())
        return I;
    I << qimage;
    return I;
}

QStringList search_files(QString dir,QString filter)
{
    QStringList dir_list,src_list;
    dir_list << dir;
    for(int i = 0;i < dir_list.size();++i)
    {
        QDir cur_dir = dir_list[i];
        QStringList new_list = cur_dir.entryList(QStringList(""),QDir::AllDirs|QDir::NoDotAndDotDot);
        for(int index = 0;index < new_list.size();++index)
            dir_list << cur_dir.absolutePath() + "/" + new_list[index];
        QStringList file_list = cur_dir.entryList(QStringList(filter),QDir::Files|QDir::NoSymLinks);
        for (int index = 0;index < file_list.size();++index)
            src_list << dir_list[i] + "/" + file_list[index];
    }
    return src_list;
}



bool load_file_name(void)
{
    auto app_path = tipl::qt::to_path(QCoreApplication::applicationDirPath());
    auto atlas_dir = app_path/"atlas";
    auto tract_dir = app_path/"tract";
    auto unet_dir = app_path/"unet";

    auto find_full_path = [app_path](const std::string& name)
    {
        std::filesystem::path file_path(name);

        std::filesystem::path app_dir_file = app_path/file_path;
        if(std::filesystem::exists(app_dir_file))
            return app_dir_file.u8string();

        std::filesystem::path cwd_file = std::filesystem::current_path()/file_path;
        if(std::filesystem::exists(cwd_file))
            return cwd_file.u8string();

        return name;
    };


    device_content_file = find_full_path("device.txt");
    topup_param_file = find_full_path("topup_param.txt");

    if(!std::filesystem::exists(atlas_dir))
    {
        if(tipl::show_prog)
            QMessageBox::critical(nullptr,"ERROR",QString::fromStdString("Cannot find atlas folder at " + atlas_dir.u8string()));
        tipl::error() << "Cannot find atlas folder at " + atlas_dir.u8string();
        return false;
    }
    if(!std::filesystem::exists(tract_dir))
    {
        if(tipl::show_prog)
            QMessageBox::critical(nullptr,"ERROR",QString::fromStdString("Cannot find tract folder at " + tract_dir.u8string()));
        tipl::error() << "Cannot find tract folder at " + tract_dir.u8string();
        return false;
    }

    std::vector<std::string> species_list(tipl::get_directories(atlas_dir));
    {
        auto get_rank = [](const std::string& d)
        {
            int rank = 0;
            for(const auto& k : {"human","human-neonate","chimpanzee","rhesus","marmoset","rat","mouse"})
            {
                if(d == k)
                    return rank;
                ++rank;
            }
            return rank;
        };

        std::sort(species_list.begin(),species_list.end(),[&](const std::string& a,const std::string& b)
        {
            int ra = get_rank(a),rb = get_rank(b);
            return ra != rb ? ra < rb : a < b;
        });
    }

    QDir().mkpath(ai_project_dir = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation)+"/ai_projects");
    QDir().mkpath(QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation)+"/unet");

    struct readme_entry
    {
        std::string name,desc,url,nz;
    };
    auto parse_readme = [](const std::filesystem::path& file)
    {
        std::vector<readme_entry> out;
        if(!std::filesystem::exists(file))
            return out;
        for(const auto& line : tipl::read_text_file(file))
        {
            if(std::count(line.begin(),line.end(),'|') != 4 ||
               !tipl::contains(line,".nz") || !tipl::contains(line,"https"))
                continue;
            auto col = tipl::split(line,'|');
            auto link = tipl::trim_space(col[3]);
            auto b = link.find("https");
            auto e = link.find(')',b);
            auto url = link.substr(b,e-b);
            // a GitHub release asset downloads as fdh:// to fail over across the Fiber Data Hub sources
            if(auto p = url.find("/releases/download/");tipl::begins_with(url,"https://github.com/") && p != std::string::npos)
                url = "fdh://"+url.substr(19,p-19)+url.substr(p+18);
            out.push_back({tipl::trim_space(col[1]),col[2],url,tipl::to_lower(std::filesystem::path(url).filename().u8string())});
        }
        return out;
    };

    const auto unet_entries = parse_readme(unet_dir/"README.md");
    model_http.clear();
    for(const auto& e : parse_readme(app_path/"model"/"README.md"))
        model_http.push_back(e.url);

    for(const auto& species : species_list)
    {
        if(!std::filesystem::exists(atlas_dir/species/(species+"_QA.nii.gz")) ||
           !std::filesystem::exists(atlas_dir/species/(species+"_ISO.nii.gz")))
            continue;
        template_name_list.push_back(species);
        // under tract/
        fib_template_list.push_back((tract_dir/(species+".fz")).string());
        tract_template_list.push_back((tract_dir/(species+".tt.gz")).string());

        // under atlas/[species]
        qa_template_list.push_back((atlas_dir/species/(species+"_QA.nii.gz")).string());
        iso_template_list.push_back((atlas_dir/species/(species+"_ISO.nii.gz")).string());
        t1w_template_list.push_back((atlas_dir/species/(species+"_T1w.nii.gz")).string());
        t2w_template_list.push_back((atlas_dir/species/(species+"_T2w.nii.gz")).string());
        wm_template_list.push_back((atlas_dir/species/(species+"_WM.nii.gz")).string());

        // find all unet models under unet/
        {
            std::vector<std::string> http_list,desc_list,name_list;
            auto species_prefix = tipl::to_lower(species)+"_";
            for(const auto& e : unet_entries)
            {
                if(!tipl::begins_with(e.nz,species_prefix))
                    continue;
                http_list.push_back(e.url);
                name_list.push_back(e.name);
                desc_list.push_back(e.desc);
            }
            unet_http.push_back(std::move(http_list));
            unet_names.push_back(std::move(name_list));
            unet_desc.push_back(std::move(desc_list));
        }
    }
    if(template_name_list.empty())
    {
        if(tipl::show_prog)
            QMessageBox::critical(nullptr,"ERROR",QString::fromStdString("Cannot find template images at " + atlas_dir.u8string()));
        tipl::error() << "Cannot find template images at " + atlas_dir.u8string();
        return false;
    }
    return true;
}

const char* version_string = "Sun \"\xe5\xad\xab\"";
const char* build_date = __DATE__;
std::string dsi_studio_citation = std::string("DSI Studio (doi:10.1038/s41592-025-02762-8), ") + version_string + " " + build_date + " ";
int map_ver = 202408;
int src_ver = 202408;
int fib_ver = 202504; // fib without fixel, readable by older builds
int fixel_ver = 202610; // fib with fixel, the newest format this build reads
bool has_cuda = false;
void check_cuda(std::string& error_msg);
bool init_application(void)
{
    QCoreApplication::setOrganizationName("LabSolver");
    QCoreApplication::setApplicationName("DSI Studio");

    if(tipl::show_prog)
    {
        #ifdef __APPLE__
        QFont font;
        font.setFamily(QString::fromUtf8("Arial"));
        QApplication::setFont(font);
        // 2024/04/09 Users reported file open won't work after update MacOS
        QCoreApplication::setAttribute(Qt::AA_DontUseNativeDialogs);
        #endif
        QSettings settings;
        QString style = settings.value("styles","Fusion").toString();
        if(style != "default" && !style.isEmpty())
            QApplication::setStyle(style);

        if(QApplication::palette().color(QPalette::Window).lightnessF() < 0.5)
        {
            // Iterate over available styles to find one that produces a white window background.
            QStringList availableStyles = QStyleFactory::keys();
            bool foundLightStyle = false;
            QString lightStyleName;
            for(const QString &s : availableStyles)
            {
                QApplication::setStyle(s);
                if(QApplication::palette().color(QPalette::Window).lightnessF() >= 0.5)
                {
                    foundLightStyle = true;
                    lightStyleName = s;
                    break;
                }
            }
            // If a light style was found, update the application style and save it to QSettings.
            if(foundLightStyle)
            {
                QApplication::setStyle(lightStyleName);
                settings.setValue("styles", lightStyleName);
            }
        }



    }

    if(!load_file_name())
        return false;

    if constexpr(tipl::use_cuda)
    {
        std::string cuda_msg;
        check_cuda(cuda_msg);
        if(!has_cuda)
        {
            tipl::has_gpu = false;
            if(tipl::show_prog)
                QMessageBox::critical(nullptr,"ERROR",cuda_msg.c_str());
            return false;
        }
        else
            tipl::out() << "Enable multi-thread CPU/GPU computation";
    }
    else
        tipl::out() << "Enable multi-thread CPU computation ";
    return true;
}

void move_current_dir_to(const std::string& file_name)
{
    auto dir = std::filesystem::path(file_name).parent_path();
    if(dir.empty())
    {
        tipl::out() << "current directory is " << std::filesystem::current_path() << std::endl;
        return;
    }
    tipl::out() << "change current directory to " << dir << std::endl;
    std::filesystem::current_path(dir);
}


int rec(tipl::program_option<tipl::out>& po);
int trk(tipl::program_option<tipl::out>& po);
int src(tipl::program_option<tipl::out>& po);
int ana(tipl::program_option<tipl::out>& po);
int exp(tipl::program_option<tipl::out>& po);
int atl(tipl::program_option<tipl::out>& po);
int db(tipl::program_option<tipl::out>& po);
int tmp(tipl::program_option<tipl::out>& po);
int cnt(tipl::program_option<tipl::out>& po);
int vis(tipl::program_option<tipl::out>& po);
int ren(tipl::program_option<tipl::out>& po);
int cnn(tipl::program_option<tipl::out>& po);
int qc(tipl::program_option<tipl::out>& po);
int reg(tipl::program_option<tipl::out>& po);
int atk(tipl::program_option<tipl::out>& po);
int xnat(tipl::program_option<tipl::out>& po);
int img(tipl::program_option<tipl::out>& po);
int ai(tipl::program_option<tipl::out>& po);
static const std::unordered_map<std::string, int(*)(tipl::program_option<tipl::out>&)> action_map = {
    {"rec", rec},
    {"trk", trk},
    {"src", src},
    {"ana", ana},
    {"exp", exp},
    {"atl", atl},
    {"db", db},
    {"tmp", tmp},
    {"cnt", cnt},
    {"cnt_cl", cnt},
    {"vis", vis},
    {"ren", ren},
    {"qc", qc},
    {"reg", reg},
    {"atk", atk},
    {"xnat", xnat},
    {"img", img},
    {"ai", ai},
};


int run_action(tipl::program_option<tipl::out>& po)
{
    std::string action = po.get("action");
    tipl::progress prog("run "+ action);
    auto it = action_map.find(action);
    if (it != action_map.end())
        return it->second(po);
    return tipl::error() << "unknown action: " << action,1;
}

int run_action_with_wildcard(tipl::program_option<tipl::out>& po)
{
    tipl::progress prog("command line");
    std::string action = po.get("action");
    tipl::max_thread_count = po.has("thread_count") ? po.get("thread_count",tipl::max_thread_count) : tipl::max_thread_count;

    std::string loop;
    if(po.has("loop"))
        loop = po.get("loop");
    else
    {
        std::unordered_set<std::string> excluded_actions = {"atk", "src", "qc", "db", "tmp"};
        if (excluded_actions.find(action) == excluded_actions.end() &&
            po.has("source") &&
            po.get("source").find('*') != std::string::npos)
            loop = po.get("source");
    }
    if(loop.empty())
    {
        if(run_action(po))
            return 1;
    }
    else
    // loop
    {
        std::vector<std::filesystem::path> loop_files;
        if(!tipl::search_filesystem(loop,loop_files))
        {
            tipl::error() << "no file found: " << loop;
            return 1;
        }
        tipl::out() << "a total of " << loop_files.size() << " files found" << std::endl;
        std::vector<std::pair<std::string,std::string> > wildcard_list;
        po.get_wildcard_list(wildcard_list);

        for(size_t i = 0;prog(i,loop_files.size());++i)
        {
            // clear --other_slices
            other_slices.clear();
            // apply '*' to other arguments
            for(const auto& wildcard : wildcard_list)
            {
                if(wildcard.first == "loop")
                    continue;
                std::istringstream in2(wildcard.second);
                std::string apply_wildcard;
                std::string each;
                while(std::getline(in2,each,','))
                {
                    std::string apply_wildcard_each;
                    if(each.find('*') == std::string::npos)
                        apply_wildcard_each = each;
                    else
                    if(!tipl::match_files(loop,loop_files[i].u8string(),each,apply_wildcard_each))
                    {
                        tipl::error() << "cannot translate " << wildcard.second <<
                                     " at --" << wildcard.first << std::endl;
                        return 1;
                    }
                    if(!apply_wildcard.empty())
                        apply_wildcard += ",";
                    apply_wildcard += apply_wildcard_each;
                }
                tipl::out() << wildcard.first << "=" << wildcard.second << "->" << apply_wildcard;
                po.set(wildcard.first.c_str(),apply_wildcard);
            }
            if(run_action(po) && !po.has("continue_on_error"))
                return 1;
        }
    }
    return prog.aborted() ? 1 : 0;
}
int gpu_count = 0;
extern console_stream console;
MainWindow* main_window = nullptr;

int main(int ac, char *av[])
{
    auto send_to_running = [](const QByteArray& payload,int& exit_code)
    {
        QLocalSocket socket;
        socket.connectToServer(qEnvironmentVariable("DSI_STUDIO_SOCKET","dsi-studio")); // the launching GUI's own pipe when set
        if(!socket.waitForConnected(5000))
            return false;
        socket.write(payload);
        socket.flush();
        socket.waitForBytesWritten(5000);
        socket.waitForReadyRead(5000);
        auto reply = socket.readAll();
        if(reply.isEmpty())
            reply = "TIMEOUT";
        std::cout << reply.constData() << std::endl;
        socket.disconnectFromServer();
        auto doc = QJsonDocument::fromJson(reply);
        exit_code = doc.isObject() && doc.object()["status"] == "success" ? 0 : 1;
        return true;
    };

    bool is_fdh_arg = (ac == 3 && std::string(av[1]) == "--open-fdh");
    QString startup_fdh_uri = is_fdh_arg ? QString::fromUtf8(av[2]).trimmed() : QString();
    if(int rc = 1;is_fdh_arg && send_to_running("FDH:"+startup_fdh_uri.toUtf8(),rc))
        return rc;

    if(ac == 2)
    {
        if(std::string(av[1]) == "--version")
            return std::cout << dsi_studio_citation << std::endl,0;
        if(int rc = 1;send_to_running(av[1],rc))
            return rc;
        if(QByteArray(av[1]).trimmed().startsWith('{'))
            return std::cout << "NO_INSTANCE\n" << std::endl,1;
    }

    std::cout << dsi_studio_citation << std::endl;

    tipl::program_option<tipl::out> po;
    if(!is_fdh_arg && (ac > 2 || (ac == 2 && std::string(av[1]) == "--interact")))
    {
        try
        {
            if(!po.parse(ac,av) || (!po.has("interact") && !po.check("action")))
                return tipl::error() << po.error_msg,1;

            std::vector<std::string> action_list;
            for(const auto& each : action_map)
                action_list.push_back(each.first);
            std::string action = po.get("action",action_list,"qc");
            if(action != "vis" && action != "cnt")
            {
                QCoreApplication cmd(ac,av);
                if(!init_application())
                    return 1;
                if(run_action_with_wildcard(po))
                    return 1;
                po.check_end_param<tipl::warning>();
                return 0;
            }
            if(!po.check("source"))
                return 1;
        }
        catch(const std::exception& e ) {
            tipl::error() << e.what() << std::endl;
            return 1;
        }
        catch(...)
        {
            tipl::error() <<"unknown error occurred" << std::endl;
            return 1;
        }
    }


    QApplication a(ac,av);
    struct fdh_url_filter : QObject
    {
        QString pending;
        MainWindow* win = nullptr;
        bool eventFilter(QObject* obj,QEvent* e) override
        {
            QString u = e->type() == QEvent::FileOpen ? static_cast<QFileOpenEvent*>(e)->url().toString().trimmed() : QString();
            if(!u.startsWith("fdh://",Qt::CaseInsensitive))
                return QObject::eventFilter(obj,e);
            if(win)
                QTimer::singleShot(0,win,[w = win,u](){w->openFdhUri(u);});
            else
                pending = u;
            return true;
        }
    } url_filter;
    a.installEventFilter(&url_filter);

    try
    {
        tipl::show_prog = true;
        if(!po.has("action"))
            console.attach();
        tipl::progress prog(dsi_studio_citation);
        if(!init_application())
            return 1;
        MainWindow w;
        w.setWindowTitle(dsi_studio_citation.c_str());
        main_window = &w;
        // presentation mode
        QStringList fib_list = QDir(QCoreApplication::applicationDirPath()+ "/presentation").
                                entryList(QStringList("*fib.gz") << QString("*.fz"),QDir::Files|QDir::NoSymLinks);
        if(fib_list.size())
        {
            w.hide();
            w.loadFib(QCoreApplication::applicationDirPath() + "/presentation/" + fib_list[0]);
        }
        else
            w.show();


        register_fdh_protocol(false);
        url_filter.win = &w;
        if(ac == 2)
            w.openFile(QStringList() << av[1]);
        if(QString fdh_uri = !startup_fdh_uri.isEmpty() ? startup_fdh_uri : url_filter.pending;!fdh_uri.isEmpty())
            QTimer::singleShot(0,&w,[&w,fdh_uri](){w.openFdhUri(fdh_uri);});

        // every GUI serves agents on its own pipe, given as DSI_STUDIO_SOCKET to the agents it launches; only the GUI
        // holding the lock also serves the legacy "dsi-studio" pipe, so no two GUIs listen on that name
        QLocalServer server,legacy_server;
        QLockFile legacy_lock(QDir::tempPath()+"/dsi-studio.lock");
        auto serve = [&w](QLocalServer& each,const QString& name)
        {
            each.setSocketOptions(QLocalServer::WorldAccessOption); // a user-only socket can refuse an agent's sandboxed or differently-run commands
            if(!each.listen(name))
                return false;
            QObject::connect(&each, &QLocalServer::newConnection, [&each,&w]()
            {
                QLocalSocket *clientSocket = each.nextPendingConnection();
                if (clientSocket)
                {
                    clientSocket->waitForReadyRead(500);
                    auto request = clientSocket->readAll();
                    // a large request arrives in several chunks: read until the JSON is complete or the client stops sending
                    while(request.trimmed().startsWith('{') && QJsonDocument::fromJson(request).isNull() &&
                          clientSocket->waitForReadyRead(5000))
                        request += clientSocket->readAll();
                    auto status_reply = [](QString status,QString error = {})
                    {
                        QJsonObject reply{{"status",status}};
                        if(!error.isEmpty())
                            reply["error"] = error;
                        return QJsonDocument(reply).toJson(QJsonDocument::Compact);
                    };
                    if(request.startsWith("FDH:"))
                    {
                        bool busy = tipl::progress::is_running(); // open_fdh_uri validates the link
                        clientSocket->write(status_reply(busy ? "busy" : "success"));
                        if(!busy)
                            QTimer::singleShot(0,&w,[&w,uri = QString::fromUtf8(request.mid(4)).trimmed()](){w.openFdhUri(uri);});
                    }
                    else if(request.trimmed().startsWith('{'))
                    {
                        QByteArray reply;
                        w.ai_agent->ai_request(request,reply);
                        clientSocket->write(reply);
                    }
                    else
                    {
                        auto file_name = QString::fromUtf8(request).trimmed();
                        tipl::out() << "local server file request: "
                                    << file_name.toStdString();

                        bool busy = tipl::progress::is_running();
                        bool exists = QFileInfo::exists(file_name);

                        if(!busy && exists)
                        {
                            w.openFile(QStringList() << request);
                            w.show();
                            w.setWindowState((w.windowState() & ~Qt::WindowMinimized) |
                                             Qt::WindowActive);
                            w.raise();
                            w.activateWindow();
                        }
                        clientSocket->write(
                            busy ? status_reply("busy") :
                            exists ? status_reply("success") :
                            status_reply("error",
                                "invalid request: direct text is only accepted as an existing "
                                "file path. Read ai/DSI_STUDIO_AI_MANUAL.md and resend the request as JSON."));
                    }
                    clientSocket->flush();
                    clientSocket->waitForBytesWritten(500);
                    clientSocket->disconnectFromServer();
                    clientSocket->deleteLater();
                }
            });
            return true;
        };
        w.setProperty("ai_available",serve(server,"dsi-studio-ai-"+QUuid::createUuid().toString(QUuid::WithoutBraces)));
        if(w.property("ai_available").toBool())
            qputenv("DSI_STUDIO_SOCKET",server.fullServerName().toUtf8()); // inherited by the agents this instance launches
        else
            tipl::error() << "cannot start local server: " << server.errorString().toStdString();
        if(legacy_lock.tryLock(0))
        {
            QLocalServer::removeServer("dsi-studio"); // a crashed instance's stale socket file would block listen
            if(!serve(legacy_server,"dsi-studio"))
                tipl::warning() << "cannot serve the legacy dsi-studio pipe: " << legacy_server.errorString().toStdString();
        }
        if(po.has("action"))
        {
            auto result = run_action_with_wildcard(po);
            po.check_end_param<tipl::warning>();
            if(!po.has("stay_open"))
                return result;
        }
        return a.exec();
    }
    catch(const std::bad_alloc&)
    {
        QMessageBox::critical(0,"ERROR","insufficient memory.");
    }
    catch(const std::runtime_error& error)
    {
        QMessageBox::critical(0,"ERROR",error.what());
    }
    return 1;
}

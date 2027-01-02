#include <QCryptographicHash>
#include <QDir>
#include <QDate>
#include <QDateTime>
#include <QCoreApplication>
#include <QEventLoop>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QInputDialog>
#include <QJsonDocument>
#include <QJsonObject>
#include <QMessageBox>
#include <QNetworkReply>
#include <QProcess>
#include <QProgressDialog>
#include <QPushButton>
#include <QRegularExpression>
#include <QSignalBlocker>
#include <QStandardPaths>
#include <QTimer>
#include <QUrlQuery>
#include <QVBoxLayout>
#include <set>
#include <functional>

#include "fiber_data_hub.hpp"
#include "ui_fiber_data_hub.h"
#include "mainwindow.h"
#include "connectometry/db_window.h"
#include "connectometry/group_connectometry.hpp"
#include "connectometry/group_connectometry_analysis.h"

extern QString access_token; // github token received at registration
bool download_file(const std::string& url,const std::filesystem::path& local_path,std::string& error_msg,bool check_size);

namespace {

enum HubItemType { ItemAccount = 1, ItemRepo = 2, ItemDataset = 3, ItemPlaceholder = 4 };
enum HubItemRole {
    RoleItemType = Qt::UserRole + 10,
    RoleAccountId,
    RoleAccountLabel,
    RoleAccountNote,
    RoleRepoId,
    RoleRepoNote,
    RoleTag,
    RoleSortOrder,
    RoleNumeric,
    RolePopulatedKey,
};

QString parse_repo_label_note(const QString& id,const QString& label)
{
    QString lbl = label.trimmed();
    if(lbl.isEmpty() || lbl == id)
        return {};
    static const QRegularExpression re("\\(([^()]+)\\)\\s*$");
    auto m = re.match(lbl);
    return m.hasMatch() ? m.captured(1).trimmed() : QString();
}

class HubTreeItem : public QTreeWidgetItem
{
public:
    using QTreeWidgetItem::QTreeWidgetItem;
    bool operator<(const QTreeWidgetItem& other) const override
    {
        auto* tw = treeWidget();
        bool desc = tw && tw->header() && tw->header()->sortIndicatorOrder() == Qt::DescendingOrder;
        int t1 = data(0,RoleItemType).toInt();
        int t2 = other.data(0,RoleItemType).toInt();
        if(t1 == ItemAccount || t1 == ItemRepo)
        {
            int o1 = data(0,RoleSortOrder).toInt(),o2 = other.data(0,RoleSortOrder).toInt();
            return desc ? (o1 > o2) : (o1 < o2);
        }
        if(t1 == ItemPlaceholder || t2 == ItemPlaceholder)
            return desc ? (t1 < t2) : (t1 > t2);
        int col = tw ? tw->sortColumn() : 0;
        if(col == 1 || col == 2)
            return data(col,RoleNumeric).toLongLong() < other.data(col,RoleNumeric).toLongLong();
        return text(col).compare(other.text(col),Qt::CaseInsensitive) < 0;
    }
};

const QRegularExpression split_tag("_[1-9][0-9]?$"); // <name>_1 ... <name>_99 aggregate into <name>

void add_loading_item(QTreeWidgetItem* parent)
{
    auto* item = new HubTreeItem(parent);
    item->setText(0,"Loading...");
    item->setForeground(0,QColor("#6e717a"));
    item->setData(0,RoleItemType,ItemPlaceholder);
    item->setFlags(Qt::ItemIsEnabled);
}

} // namespace

// Aggregates raw releases into per-dataset summaries (pure, safe to run off the UI thread)
std::vector<FiberDataHub::catalog_entry> FiberDataHub::aggregate_tags(const QJsonArray& tag_list,const QString& src_id,const QString& src_type,bool is_restricted)
{
    struct agg_data
    {
        QString title,note;
        std::set<std::string> subjects;
        QJsonArray assets;
    };
    std::map<QString,agg_data> agg;
    const bool is_flat = !is_restricted && src_type == "flat_http";
    const bool is_gh = !is_restricted && src_type == "github_releases";
    for(const auto& release : tag_list)
    {
        auto object = release.toObject();
        auto tag = object.value("tag_name").toString().remove(split_tag);
        auto& entry = agg[tag];
        if(auto body = object.value("body").toString();!body.isEmpty() || entry.note.isEmpty())
            entry.note = body;
        if(auto title = object.value("name").toString();!title.isEmpty() || entry.title.isEmpty())
            entry.title = title;
        for(const auto& each : object.value("assets").toArray())
        {
            auto asset = each.toObject();
            bool available = false;
            if(is_restricted)
                available = !asset.value("url").toString().isEmpty();
            else if(is_flat)
            {
                if(!asset.value("path").toString().isEmpty())
                    for(const auto& m : asset.value("mirrors").toArray())
                        if(m.toString() == src_id)
                        {
                            available = true;
                            break;
                        }
            }
            else if(is_gh)
                available = !asset.value("browser_download_url").toString().isEmpty();
            if(!available)
                continue;
            entry.assets.append(each);
            auto fn = asset.value("name").toString().toStdString();
            if(fn.empty() || fn.back() != 'z' || tipl::ends_with(fn,{".db.fz",".dz"}))
                continue;
            entry.subjects.insert(fn.substr(0,std::min(fn.find('_'),fn.find('.'))));
        }
    }
    std::vector<FiberDataHub::catalog_entry> out;
    out.reserve(agg.size());
    for(auto& [tag,data] : agg)
    {
        if(is_flat && data.assets.isEmpty())
            continue;
        FiberDataHub::catalog_entry e;
        e.tag = tag;
        e.title = std::move(data.title);
        e.note = std::move(data.note);
        e.subj_n = data.subjects.size();
        e.assets = std::move(data.assets);
        out.push_back(std::move(e));
    }
    return out;
}

FiberDataHub::FiberDataHub(MainWindow* parent):
    QMainWindow(parent),main_window(*parent),ui(new Ui::FiberDataHub)
{
    // Initialize interface
    {
        ui->setupUi(this);
        ui->github_tree->setColumnWidth(0,155);
        ui->github_tree->setColumnWidth(1,68);
        ui->github_tree->setColumnWidth(2,54);
        ui->github_release_note->setCurrentIndex(0);
        ui->github_open_file->setVisible(false);
        ui->github_open_file_mode->setVisible(false);
        ui->widget_12->setVisible(false);
        ui->download_dir->setText(main_window.work_dir());
        ui->github_note->setReadOnly(true);
        ui->github_note->setOpenExternalLinks(true);
        hub_source = new QComboBox(ui->github_release_note);
        hub_source->setSizeAdjustPolicy(QComboBox::AdjustToContents);
        hub_source->setToolTip("Fiber Data Hub source");
        auto* corner = new QWidget(ui->github_release_note);
        auto* corner_layout = new QHBoxLayout(corner);
        corner_layout->setContentsMargins(0,0,0,0);
        corner_layout->setSpacing(4);
#if defined(Q_OS_WIN) || defined(Q_OS_LINUX)
        auto* reg_btn = new QPushButton("Register fdh://",corner);
        reg_btn->setToolTip("Register this DSI Studio to open fdh:// links from your browser");
        connect(reg_btn,&QPushButton::clicked,this,[this]()
        {
            if(register_fdh_protocol(true))
                QMessageBox::information(this,"Fiber Data Hub","Registered fdh:// links to this DSI Studio.");
            else
                QMessageBox::warning(this,"Fiber Data Hub","Could not register fdh:// links.");
        });
        corner_layout->addWidget(reg_btn);
#endif
        corner_layout->addWidget(hub_source);
        ui->github_release_note->setCornerWidget(corner,Qt::TopRightCorner);
        connect(hub_source,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this](int idx)
        {
            if(idx < 0 || !fetch_github)
                return;
            pending_fdh_uri.clear();
            clear_file_view();
            ui->widget_12->setVisible(false);
            QString prev_repo = cur_repo;
            QString prev_tag = cur_tag;
            std::set<QString> was_expanded;
            {
                QSignalBlocker block(ui->github_tree);
                for(const auto& [rid,ritem] : repo_items)
                {
                    if(ritem->isExpanded())
                        was_expanded.insert(rid);
                    qDeleteAll(ritem->takeChildren());
                    ritem->setText(1,{});
                    ritem->setText(2,{});
                    ritem->setData(0,RolePopulatedKey,QVariant());
                    ritem->setChildIndicatorPolicy(QTreeWidgetItem::ShowIndicator);
                }
            }
            for(const auto& r : repo_list)
                if(catalog_entries.count(cache_key(r)) || QFile::exists(cache_file(cache_key(r))))
                    populate_repo_children(r,false);
            for(const auto& rid : was_expanded)
                populate_repo_children(rid,true);
            if(!prev_repo.isEmpty() && repo_items.count(prev_repo))
            {
                cur_tag = prev_tag;
                populate_repo_children(prev_repo,true);
                if(auto* ds_item = !prev_tag.isEmpty() ? find_dataset_item(prev_repo,prev_tag) : nullptr)
                    select_dataset_item(ds_item);
            }
            apply_tree_filter(ui->dataset_filter->text());
            on_github_release_files_itemSelectionChanged();
        });
    }

    downloads.get = [this](const QString& url){return main_window.get(url);};
    downloads.on_progress = [this](const QString& url){downloads.paint(ui->github_release_files,4,0,url);};
    downloads.on_change = [this](void){on_github_release_files_itemSelectionChanged();};
    downloads.on_finished = [this](const QString& error)
    {
        if(!error.isEmpty())
            QMessageBox::critical(this,"ERROR",error);
    };

    if(!initialize())
        QMessageBox::warning(this,"Fiber Data Hub",QString::fromStdString(error_msg));
}

FiberDataHub::~FiberDataHub()
{
    {
        std::lock_guard<std::mutex> lock(worker_mtx);
        worker_stop = true;
        worker_jobs.clear();
    }
    worker_cv.notify_one();
    if(worker_thread.joinable())
        worker_thread.join();
    delete ui;
}

void FiberDataHub::enqueue_worker(const QString& key,std::function<void(void)> fn,bool high_priority)
{
    {
        std::lock_guard<std::mutex> lock(worker_mtx);
        if(!worker_thread.joinable())
        {
            worker_thread = std::thread([this](void)
            {
                for(;;)
                {
                    std::function<void(void)> fn;
                    {
                        std::unique_lock<std::mutex> lk(worker_mtx);
                        worker_cv.wait(lk,[this](void){return worker_stop || !worker_jobs.empty();});
                        if(worker_stop)
                            return;
                        fn = std::move(worker_jobs.front().second);
                        worker_jobs.pop_front();
                    }
                    try
                    {
                        if(fn)
                            fn();
                    }
                    catch(...)
                    {
                    }
                }
            });
        }
        if(high_priority)
            worker_jobs.push_front({key,std::move(fn)});
        else
            worker_jobs.push_back({key,std::move(fn)});
    }
    worker_cv.notify_one();
}

QString FiberDataHub::github_api_base(void) const
{
    for(const auto& src : hub_sources)
        if(src.type == "github_releases")
            return src.base;
    return "https://api.github.com"; // fallback solely for access_token-authenticated data-restricted/* repos
}

// adds the repositories under data-restricted, called again by the main window once registration returns the token
void FiberDataHub::list_restricted_repos(void)
{
    if(access_token.isEmpty())
        return;
    auto reply = main_window.get(QUrl(github_api_base()+"/orgs/data-restricted/repos?type=all&per_page=100"));
    connect(reply.get(),&QNetworkReply::finished,this,[this,reply]() mutable
    {
        if(reply->error() != QNetworkReply::NoError)
            tipl::warning() << "cannot list data-restricted repositories: " << reply->errorString().toStdString();
        else
        {
            bool added = false;
            for(const auto& each : QJsonDocument::fromJson(reply->readAll()).array())
                if(auto repo = each.toObject().value("full_name").toString();!repo.isEmpty() && !repo.contains("/.") && !repo_items.count(repo))
                {
                    account_meta["data-restricted"] = {"Restricted","Access-controlled repositories requiring registration token",999};
                    add_repo_item(repo,repo,int(repo_list.size())); // name contains "restricted", so files are fetched with token
                    if(QFile::exists(cache_file(cache_key(repo))))
                        populate_repo_children(repo,false);
                    added = true;
                }
            if(added)
            {
                refresh_account_headers();
                apply_tree_filter(ui->dataset_filter->text());
            }
        }
        reply.reset();
    });
}

void FiberDataHub::clear_file_view(void)
{
    ui->github_release_files->setRowCount(0);
    ui->file_count->clear();
    for(int tab = ui->github_release_note->count()-1;tab > 0;--tab)
        ui->github_release_note->removeTab(tab);
    github_tsv_link.resize(1);
}

void FiberDataHub::parse_accounts_meta(const QJsonObject& sources_root)
{
    // label and note from "accounts", ordered by each account's first repo
    auto accounts = sources_root.value("accounts").toObject();
    int order = 0;
    std::set<QString> seen;
    for(const auto& each : sources_root.value("repos").toArray())
        if(auto id = each.toObject().value("id").toString().section('/',0,0).trimmed();seen.insert(id).second)
        {
            auto info = accounts.value(id).toObject();
            account_meta[id] = {info.value("label").toString().trimmed(),info.value("note").toString().trimmed(),order++};
        }
}

QTreeWidgetItem* FiberDataHub::ensure_account_item(const QString& account)
{
    auto& item = account_items[account]; // labeled by refresh_account_headers
    if(!item)
    {
        item = new HubTreeItem(ui->github_tree);
        item->setData(0,RoleItemType,ItemAccount);
        item->setData(0,RoleAccountId,account);
        QFont bold = ui->github_tree->font();
        bold.setBold(true);
        item->setFont(0,bold);
        item->setFirstColumnSpanned(true);
        item->setExpanded(true); // accounts start expanded at first level showing repos
    }
    return item;
}

void FiberDataHub::add_repo_item(const QString& repo_id,const QString& raw_label,int order)
{
    QString account = repo_id.section('/',0,0);
    QString note = parse_repo_label_note(repo_id,raw_label);
    repo_list.push_back(repo_id);
    auto* item = repo_items[repo_id] = new HubTreeItem(ensure_account_item(account));
    QFont repo_font = ui->github_tree->font();
    repo_font.setBold(true);
    item->setFont(0,repo_font);
    item->setText(0,repo_id.section('/',1));
    item->setText(3,note);
    item->setForeground(3,QColor("#5f6368"));
    item->setData(0,RoleItemType,ItemRepo);
    item->setData(0,RoleAccountId,account);
    item->setData(0,RoleRepoId,repo_id);
    item->setData(0,RoleRepoNote,note);
    item->setData(0,RoleSortOrder,order);
    item->setChildIndicatorPolicy(QTreeWidgetItem::ShowIndicator);
    QString tip = note.isEmpty() ? repo_id : QString("%1 (%2)").arg(repo_id,note);
    for(int c = 0;c < 4;++c)
        item->setToolTip(c,tip);
}

void FiberDataHub::refresh_account_headers(void)
{
    for(const auto& [acct,item] : account_items)
    {
        const auto& meta = account_meta[acct];
        QString lbl = meta.label.isEmpty() ? QString(acct).remove(QRegularExpression("^data-")) : meta.label;
        item->setText(0,QString("%1 (%2) · %3 %4").arg(lbl,acct).arg(item->childCount()).arg(item->childCount() == 1 ? "repo" : "repos"));
        item->setData(0,RoleAccountLabel,lbl);
        item->setData(0,RoleAccountNote,meta.note);
        item->setData(0,RoleSortOrder,meta.order);
        QString tip = meta.note.isEmpty() ? QString("%1 (%2)").arg(lbl,acct) : QString("%1 (%2)\n%3").arg(lbl,acct,meta.note);
        item->setToolTip(0,tip);
    }
}

QTreeWidgetItem* FiberDataHub::find_dataset_item(const QString& repo,const QString& tag) const
{
    auto it = repo_items.find(repo);
    if(it == repo_items.end())
        return nullptr;
    QTreeWidgetItem* ritem = it->second;
    for(int i = 0;i < ritem->childCount();++i)
    {
        auto* ch = ritem->child(i);
        if(ch->data(0,RoleItemType).toInt() == ItemDataset && ch->data(0,RoleTag).toString() == tag)
            return ch;
    }
    return nullptr;
}

void FiberDataHub::select_repo_item(const QString& repo)
{
    auto it = repo_items.find(repo);
    if(it == repo_items.end())
        return;
    {
        QSignalBlocker block(ui->github_tree);
        if(auto* acct = it->second->parent())
            acct->setExpanded(true);
        it->second->setExpanded(true);
    }
    ui->github_tree->setCurrentItem(it->second); // on_github_tree_currentItemChanged shows the repo and lists its datasets
    ui->github_tree->scrollToItem(it->second);
}

void FiberDataHub::select_dataset_item(QTreeWidgetItem* item)
{
    {
        QSignalBlocker block(ui->github_tree);
        ui->github_tree->setCurrentItem(item);
        ui->github_tree->scrollToItem(item);
    }
    activate_dataset_item(item);
}

const FiberDataHub::hub_source_info& FiberDataHub::current_source(void) const
{
    static const hub_source_info empty;
    int idx = hub_source ? hub_source->currentIndex() : -1;
    if(idx >= 0 && size_t(idx) < hub_sources.size())
        return hub_sources[size_t(idx)];
    return hub_sources.empty() ? empty : hub_sources.front();
}

QString FiberDataHub::cache_file(const QString& key) const
{
    QString dir = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation)+"/fiber_data_hub";
    QDir().mkpath(dir);
    return dir+"/"+QString(key).replace('/','_').replace(':','_')+".json";
}

QString FiberDataHub::asset_url(const QJsonObject& asset,bool is_restricted) const
{
    if(is_restricted)
        return asset.value("url").toString();
    const auto& src = current_source();
    if(src.type == "flat_http")
    {
        QString path = asset.value("path").toString();
        if(!path.isEmpty())
            for(const auto& m : asset.value("mirrors").toArray())
                if(m.toString() == src.id)
                    return src.base+"/"+QString::fromUtf8(QUrl::toPercentEncoding(path,"/"));
    }
    if(src.type == "github_releases")
        return asset.value("browser_download_url").toString();
    return {};
}

void FiberDataHub::get_first(QStringList urls,std::function<void(QByteArray,QString)> done,std::function<bool(const QByteArray&)> accept)
{
    auto reply = main_window.get(urls.takeFirst());
    QTimer::singleShot(30000,reply.get(),&QNetworkReply::abort);
    connect(reply.get(),&QNetworkReply::finished,this,[this,reply,urls,done = std::move(done),accept = std::move(accept)](void) mutable
    {
        QString err = reply->error() == QNetworkReply::OperationCanceledError ? QString("Network timeout") :
                      reply->error() != QNetworkReply::NoError ? showQNetworkReplyError(reply.get()) : QString();
        auto data = reply->readAll();
        reply.reset();
        if(err.isEmpty() && accept(data))
            return done(std::move(data),QString());
        if(err.isEmpty())
            err = "Invalid response format";
        if(!urls.isEmpty())
        {
            tipl::warning() << err.toStdString() << ", trying " << urls.first().toStdString();
            return get_first(urls,std::move(done),std::move(accept));
        }
        done({},err);
    });
}

// shows the README of a repository (owner/name) or an account (no '/'), fetched once per session; fallback until it arrives or if none
void FiberDataHub::show_node_readme(const QString& id,const QString& fallback)
{
    QString key = cache_key(id);
    auto it = readmes.find(key);
    ui->github_note->setMarkdown(it == readmes.end() || it->second.isEmpty() ? fallback : it->second);
    if(it != readmes.end())
        return;
    const auto& src = current_source();
    bool account = !id.contains('/');
    QString raw = "https://raw.githubusercontent.com/"+id;
    QStringList urls;
    if(id.contains("restricted"))
        urls << github_api_base()+"/repos/"+id+(account ? "/.github/contents/profile/README.md" : "/readme");
    else if(src.type == "flat_http")
        urls << src.base+"/"+id+"/README.md";
    else if(src.type == "github_releases")
        urls = account ? QStringList{raw+"/.github/HEAD/profile/README.md",raw+"/"+id+"/HEAD/README.md"} : QStringList{raw+"/HEAD/README.md"};
    if(urls.isEmpty())
        return;
    get_first(urls,[this,key](QByteArray data,QString err)
    {
        auto obj = QJsonDocument::fromJson(data).object(); // the github api wraps the file in base64 "content"
        QString md = !err.isEmpty() ? QString() : obj.contains("content") ?
                     QString::fromUtf8(QByteArray::fromBase64(obj.value("content").toString().toUtf8())) : QString::fromUtf8(data);
        readmes[key] = md;
        auto* cur = ui->github_tree->currentItem();
        if(cur && cur_tag.isEmpty() && !md.isEmpty() &&
           cache_key(cur->data(0,cur->data(0,RoleItemType).toInt() == ItemRepo ? RoleRepoId : RoleAccountId).toString()) == key)
            ui->github_note->setMarkdown(md);
    },[](const QByteArray& d){return !d.trimmed().isEmpty();});
}

void FiberDataHub::finish_catalog(catalog_input&& in)
{
    if(in.gen != catalog_gen[in.key])
        return;
    if(!in.err.isEmpty())
    {
        parsed_catalog res;
        res.key = std::move(in.key);
        res.gen = in.gen;
        res.err = std::move(in.err);
        apply_parsed_catalog(std::move(res));
        return;
    }
    QString key = in.key;
    QString cache_path = cache_file(key);
    bool is_restricted = key.contains("restricted");
    QString src_id = is_restricted ? QString() : key.section(':',0,0);
    QString src_type;
    for(const auto& s : hub_sources)
        if(s.id == src_id)
        {
            src_type = s.type;
            break;
        }
    tipl::out() << "saving file list of " << key.toStdString();
    auto payload = std::make_shared<catalog_input>(std::move(in));
    enqueue_worker(key,[this,payload,src_id,src_type,is_restricted,cache_path](void)
    {
        parsed_catalog res;
        res.key = payload->key;
        res.gen = payload->gen;
        if(!payload->raw_json.isEmpty())
        {
            auto root = QJsonDocument::fromJson(payload->raw_json).object();
            if(!root.value("tags").isArray())
                res.err = "Invalid response format";
            else
            {
                res.tags = root.value("tags").toArray();
                res.date = root.value("date").toString();
            }
        }
        else
            res.tags = std::move(payload->list);
        if(res.err.isEmpty())
        {
            if(res.date.isEmpty())
                res.date = QDate::currentDate().toString("yyyy/MM/dd");
            res.has_data = true;
            res.entries = aggregate_tags(res.tags,src_id,src_type,is_restricted);
            QJsonObject saved;
            saved["date"] = res.date;
            saved["tags"] = res.tags;
            QFile f(cache_path);
            if(f.open(QFile::WriteOnly))
                f.write(QJsonDocument(saved).toJson(QJsonDocument::Compact));
        }
        auto out = std::make_shared<parsed_catalog>(std::move(res));
        QMetaObject::invokeMethod(this,[this,out](void){apply_parsed_catalog(std::move(*out));},Qt::QueuedConnection);
    },true);
}

bool FiberDataHub::initialize()
{
    if(fetch_github)
        return !repo_list.empty();

    auto fail = [&](const QString& msg)
    {
        fetch_github = false;
        error_msg = msg.toStdString();
        return false;
    };

    // returns cached setting (triggering a background refresh when valid), or blocks on the first valid URL
    auto sync_setting = [&](const char* setting_key,const QStringList& urls,
                            std::function<bool(const QByteArray&)> accept,QString& err) -> QByteArray
    {
        QByteArray cached = settings.value(setting_key).toString().toUtf8();
        if(urls.isEmpty())
            return cached;
        if(accept(cached))
        {
            get_first(urls,[this,setting_key](QByteArray data,QString e)
            {
                if(e.isEmpty())
                    settings.setValue(setting_key,QString::fromUtf8(data));
            },std::move(accept));
            return cached;
        }
        QEventLoop loop;
        get_first(urls,[&](QByteArray data,QString e)
        {
            cached = e.isEmpty() ? data : QByteArray();
            err = e;
            loop.quit();
        },std::move(accept));
        loop.exec();
        if(!cached.isEmpty())
            settings.setValue(setting_key,QString::fromUtf8(cached));
        return cached;
    };

    // adds the accounts and the repos not yet listed in sources.json to the tree
    auto add_repos = [this](const QJsonObject& root)
    {
        parse_accounts_meta(root);
        int order = int(repo_list.size());
        for(const auto& each : root.value("repos").toArray())
            if(auto id = each.toObject().value("id").toString().trimmed();!id.isEmpty() && !repo_items.count(id))
                add_repo_item(id,each.toObject().value("label").toString(),order++);
        refresh_account_headers();
    };

    fetch_github = true;
    // Load or refresh sources.json and populate top-right source selector
    QJsonObject sources_root;
    {
        QString src_err;
        auto valid_sources = [](const QByteArray& d){return !QJsonDocument::fromJson(d).object().value("sources").toArray().isEmpty();};
        QByteArray data = settings.value("hub_sources").toString().toUtf8();
        if(valid_sources(data)) // use the cache now; look up the sources.json URLs and refresh it in the background, adding new repos
            fdh_source_urls(this,[this,add_repos,valid_sources](const QStringList& urls)
            {
                if(!urls.isEmpty())
                    get_first(urls,[this,add_repos](QByteArray fresh,QString e)
                    {
                        if(!e.isEmpty())
                            return;
                        settings.setValue("hub_sources",QString::fromUtf8(fresh));
                        add_repos(QJsonDocument::fromJson(fresh).object());
                    },valid_sources);
            });
        else
            data = sync_setting("hub_sources",fdh_source_urls(),valid_sources,src_err);
        if(!data.isEmpty())
            sources_root = QJsonDocument::fromJson(data).object();
        else if(!src_err.isEmpty())
            tipl::warning() << "cannot load Fiber Data Hub sources: " << src_err.toStdString();

        hub_sources.clear();
        for(const auto& each : sources_root.value("sources").toArray())
        {
            auto obj = each.toObject();
            QString id = obj.value("id").toString(),name = obj.value("name").toString(),
                    type = obj.value("type").toString(),base = obj.value("base").toString();
            while(base.endsWith('/'))
                base.chop(1);
            if(id.isEmpty() || base.isEmpty())
                continue;
            hub_sources.push_back({id,name.isEmpty() ? id : name,type,base});
        }
        if(hub_sources.empty())
            return fail(src_err.isEmpty() ? QString("Fiber Data Hub sources are unavailable") : "Fiber Data Hub sources error: "+src_err);

        QSignalBlocker block_src(hub_source);
        hub_source->clear();
        for(const auto& each : hub_sources)
            hub_source->addItem(each.name);
        hub_source->adjustSize();
        if(auto* c = ui->github_release_note->cornerWidget(Qt::TopRightCorner))
            c->adjustSize(),c->show();
        hub_source->show();
    }

    // Download or update optional hub welcome note
    QString url = main_window.fiber_data_hub_url(),content_err;
    QString content = QString::fromUtf8(sync_setting("hub_content",url.isEmpty() ? QStringList() : QStringList{url},
                                                     [](const QByteArray& d){return !d.isEmpty();},content_err));
    if(content.isEmpty() && !content_err.isEmpty())
        tipl::warning() << "cannot load Fiber Data Hub note: " << content_err.toStdString();

    // Populate Account -> Repo tree from sources.json and render welcome note
    {
        QSignalBlocker block(ui->github_tree);
        ui->github_tree->setSortingEnabled(false);
        ui->github_tree->clear();
        account_meta.clear();
        account_items.clear();
        repo_items.clear();
        repo_list.clear();
        add_repos(sources_root);
        if(repo_list.empty())
            return fail("No Fiber Data Hub repositories found");
        ui->github_tree->sortByColumn(0,Qt::AscendingOrder);
        ui->github_tree->setSortingEnabled(true);

        // Silently hydrate locally cached repos (zero startup network calls) so search & expand are instant
        for(const auto& r : repo_list)
            if(QFile::exists(cache_file(cache_key(r))))
                populate_repo_children(r,false);

        cur_repo = repo_list.front();
        if(!content.isEmpty()) // the note without its first line and inline images
        {
            QStringList lines = content.split('\n').mid(1);
            lines.removeIf([](const QString& line){return line.trimmed().startsWith("<img src");});
            ui->github_note->setMarkdown(welcome_md = lines.join('\n'));
        }
    }

    list_restricted_repos();
    return true;
}
bool FiberDataHub::command(const std::vector<std::string>& cmd)
{
    error_msg.clear();
    if(cmd.empty() || cmd[0].compare(0,4,"hub_"))
        return false;

    const std::string usage =
        "hub_repo | hub_tags <repo> | hub_files <repo> [tag] [text] [offset] [limit] | "
        "hub_open <repo> <tag> <file> | hub_show <repo> <tag> [file] | hub_download <repo> [tag] <file> <dir> "
        "(hub_open downloads one file if needed and opens it in a new window; hub_download only downloads, "
        "so use it for many files; [tag] and [text] empty means match all; [tag] and [text] are treated as regular expressions; "
        "hub_download's <file> is a wildcard pattern (*, ?, [...]), e.g. \"*.qsdr.fz\", matching every "
        "file in every matched tag, so one call can download many files; hub_open and hub_show take "
        "<tag> as an exact, single tag and <file> as an exact filename or the row index returned by hub_files)";

    auto fail = [&](const std::string& msg){error_msg = msg;return false;};
    auto arg = [&](size_t i){return QString::fromStdString(cmd[i]);};

    if(!initialize())
        return false;

    auto* files = ui->github_release_files;

    auto repo_dataset_items = [&](const QString& repo)
    {
        std::vector<QTreeWidgetItem*> out;
        auto it = repo_items.find(repo);
        if(it == repo_items.end())
            return out;
        for(int i = 0;i < it->second->childCount();++i)
            if(auto* ch = it->second->child(i);ch->data(0,RoleItemType).toInt() == ItemDataset)
                out.push_back(ch);
        return out;
    };

    auto select_repo = [&]()
    {
        if(cmd.size() < 2)
            return fail(usage);
        QString rid = arg(1);
        if(!repo_items.count(rid))
            return fail("repository not found");
        select_repo_item(rid);
        while(loading_keys.count(cache_key(rid)))
            QCoreApplication::processEvents(QEventLoop::WaitForMoreEvents);
        return true;
    };

    auto select_tag = [&]()
    {
        if(cmd.size() < 3)
            return fail(usage);
        auto* item = find_dataset_item(cur_repo,arg(2));
        if(!item)
            return fail("tag not found or still loading");
        select_dataset_item(item);
        return true;
    };

    auto select_file = [&]()
    {
        if(cmd.size() < 4)
            return fail(usage);

        QString value = arg(3);
        int row = -1;
        for(int i = 0;i < files->rowCount();++i)
            if(files->item(i,0)->text() == value)
            {
                row = i;
                break;
            }

        if(row < 0)
        {
            bool ok;
            int index = value.toInt(&ok);
            if(ok && index >= 0 && index < files->rowCount())
                row = index;
        }
        if(row < 0)
            return fail("file not found: use the exact filename or index returned by hub_files");

        files->setCurrentCell(row,0);
        files->selectRow(row);
        on_github_release_files_itemSelectionChanged();
        return true;
    };

    // an empty pattern is itself a valid regex that matches every string,
    // so no separate "match all" case is needed
    auto make_re = [&](const QString& pattern,const char* what,bool& ok)
    {
        QRegularExpression re(pattern,QRegularExpression::CaseInsensitiveOption);
        if(!(ok = re.isValid()))
            error_msg = std::string("invalid ")+what+" pattern: "+pattern.toStdString();
        return re;
    };

    // select and visit every tag whose name matches tag_pattern (regex, empty = all);
    // fun returns false to stop iterating early (not an error)
    auto for_each_tag = [&](const QString& tag_pattern,auto&& fun)->bool
    {
        auto ds_items = repo_dataset_items(cur_repo);
        if(ds_items.empty())
            return fail("repository data is loading; retry");
        bool ok = true;
        auto tag_re = make_re(tag_pattern,"tag",ok);
        if(!ok)
            return false;
        for(auto* item : ds_items)
        {
            QString tag_name = item->data(0,RoleTag).toString();
            if(!tag_re.match(tag_name).hasMatch())
                continue;
            select_dataset_item(item);
            if(!fun(tag_name))
                break;
        }
        return true;
    };

    if(cmd[0] == "hub_repo")
    {
        for(size_t row = 0;row < repo_list.size();++row)
            tipl::out() << row << "\t" << repo_list[row].toStdString();
        return true;
    }

    if(cmd[0] == "hub_tags")
    {
        if(!select_repo())
            return false;
        auto ds_items = repo_dataset_items(cur_repo);
        if(ds_items.empty())
            return fail("repository data is loading; retry");
        for(size_t row = 0;row < ds_items.size();++row)
            tipl::out() << row << "\t" << ds_items[row]->data(0,RoleTag).toString().toStdString();
        return true;
    }

    if(cmd[0] == "hub_files")
    {
        if(!select_repo())
            return false;

        bool ok = true;
        auto text_re = make_re(cmd.size() > 3 ? arg(3) : QString(),"text",ok);
        if(!ok)
            return false;

        int offset = cmd.size() > 4 ? arg(4).toInt(&ok) : 0;
        if(!ok || offset < 0)
            return fail("invalid offset");

        bool has_limit = cmd.size() > 5;
        int limit = has_limit ? arg(5).toInt(&ok) : 0;
        if(!ok || limit < 0)
            return fail("invalid limit");

        tipl::out() << "index\ttag\tfile\tsize\tdownloaded";
        return for_each_tag(cmd.size() > 2 ? arg(2) : QString(),[&](const QString& tag_name)
        {
            QString path = QStandardPaths::writableLocation(QStandardPaths::TempLocation)+"/"+cur_tag+"/";
            for(int row = 0;row < files->rowCount();++row)
            {
                QString name = files->item(row,0)->text();
                if(!text_re.match(name).hasMatch())
                    continue;
                if(offset)
                {
                    --offset;
                    continue;
                }
                if(has_limit && !limit)
                    return false;
                tipl::out() << row << "\t" << tag_name.toStdString() << "\t" << name.toStdString() << "\t"
                            << files->item(row,1)->text().toStdString() << "\t"
                            << QFile::exists(path+name);
                if(has_limit)
                    --limit;
            }
            return true;
        });
    }

    if(cmd[0] == "hub_open")
    {
        if(!select_repo() || !select_tag() || !select_file())
            return false;
        on_github_open_file_clicked();
        return true;
    }

    if(cmd[0] == "hub_show")
    {
        if(!select_repo() || !select_tag())
            return false;
        if(cmd.size() < 4) // no file given: show the release note explaining what this tag's dataset is
        {
            const QString& n = notes[dataset_key(cur_repo,cur_tag)];
            tipl::out() << (n.isEmpty() ? QString("(no release note for this tag)") : n).toStdString();
            return true;
        }
        if(!select_file())
            return false;
        auto row = files->currentRow();
        auto file_name = files->item(row,0)->text();
        if(!file_name.endsWith(".tsv"))
            return fail("not a .tsv file: "+file_name.toStdString());
        auto url = files->item(row,4)->text();
        tipl::out() << "downloading " << url.toStdString();
        auto reply = main_window.get(url);
        QEventLoop loop;
        QObject::connect(reply.get(),&QNetworkReply::finished,&loop,&QEventLoop::quit);
        loop.exec();
        if(reply->error() != QNetworkReply::NoError)
            return fail(("cannot download "+file_name+": "+reply->errorString()).toStdString());
        tipl::out() << QString::fromUtf8(reply->readAll()).toStdString();
        return true;
    }

    if(cmd[0] == "hub_download")
    {
        if(cmd.size() != 5)
            return fail(usage);
        if(!select_repo())
            return false;

        QDir dir(arg(4));
        if(!dir.exists())
        {
            if(!dir.mkpath("."))
                return fail("cannot create download directory");
            tipl::out() << "directory_created\t"
                        << QDir::fromNativeSeparators(dir.absolutePath()).toStdString();
        }

        ui->download_dir->setText(dir.path());
        ui->download_overwrite->setChecked(false);

        bool ok = true;
        auto file_re = make_re(QRegularExpression::wildcardToRegularExpression(arg(3)),"file",ok);
        if(!ok)
            return false;

        bool any = false;
        if(!for_each_tag(arg(2),[&](const QString& tag_name)
        {
            files->selectionModel()->clearSelection();
            for(int row = 0;row < files->rowCount();++row)
                if(file_re.match(files->item(row,0)->text()).hasMatch())
                    files->selectionModel()->select(files->model()->index(row,0),
                        QItemSelectionModel::Select | QItemSelectionModel::Rows);
            on_github_release_files_itemSelectionChanged();
            if(!files->selectionModel()->selectedRows().size())
            {
                tipl::out() << "skip\t" << tag_name.toStdString() << "\tno file matched: " << arg(3).toStdString();
                return true;
            }
            download_selected();
            any = true;
            return true;
        }))
            return false;
        while(downloads.busy(arg(1)))
            QCoreApplication::processEvents(QEventLoop::WaitForMoreEvents);
        return any || fail("no matching tag with a matching file found");
    }

    return fail(usage);
}
void FiberDataHub::render_repo_children(const QString& repo,const QString& key)
{
    auto it = repo_items.find(repo);
    auto cit = catalog_entries.find(key);
    if(it == repo_items.end() || cit == catalog_entries.end())
        return;
    QTreeWidgetItem* ritem = it->second;
    QSignalBlocker block(ui->github_tree);
    qDeleteAll(ritem->takeChildren());

    size_t total_files = 0,dataset_cnt = cit->second.size();
    QList<QTreeWidgetItem*> children;
    children.reserve(int(dataset_cnt));
    for(const auto& e : cit->second)
    {
        size_t file_n = size_t(assets[key+"\n"+e.tag].size());
        total_files += file_n;
        auto* child = new HubTreeItem();
        child->setText(0,e.tag);
        child->setText(1,QString::number(e.subj_n));
        child->setText(2,QString::number(file_n));
        child->setText(3,e.title);
        child->setData(0,RoleItemType,ItemDataset);
        child->setData(0,RoleAccountId,ritem->data(0,RoleAccountId));
        child->setData(0,RoleRepoId,repo);
        child->setData(0,RoleTag,e.tag);
        child->setData(1,RoleNumeric,qint64(e.subj_n));
        child->setData(2,RoleNumeric,qint64(file_n));
        QString dtip = e.title.isEmpty() ? (repo+"/"+e.tag) : QString("%1/%2\n%3").arg(repo,e.tag,e.title);
        for(int c = 0;c < 4;++c)
            child->setToolTip(c,dtip);
        children.append(child);
    }

    if(!children.isEmpty())
    {
        ritem->addChildren(children);
        if(ui->github_tree->isSortingEnabled())
            ritem->sortChildren(ui->github_tree->sortColumn(),ui->github_tree->header()->sortIndicatorOrder());
    }

    if(dataset_cnt == 0 && dates[key].isEmpty())
        add_loading_item(ritem);
    else
    {
        ritem->setText(1,dataset_cnt ? QString("%1 sets").arg(dataset_cnt) : QString("0 sets"));
        ritem->setText(2,total_files ? QString::number(total_files) : QString());
        ritem->setForeground(1,QColor("#5f6368"));
        ritem->setForeground(2,QColor("#5f6368"));
        ritem->setChildIndicatorPolicy(dataset_cnt ? QTreeWidgetItem::ShowIndicator : QTreeWidgetItem::DontShowIndicatorWhenChildless);
        ritem->setData(0,RolePopulatedKey,key);
    }

    if(repo == cur_repo)
        ui->tag_date->setText(dates[key].isEmpty() ? "Loading..." : "Last sync:"+dates[key]);
    apply_tree_filter(ui->dataset_filter->text());
}

void FiberDataHub::apply_parsed_catalog(parsed_catalog&& res)
{
    if(res.gen != catalog_gen[res.key])
        return;
    loading_keys.erase(res.key);
    ui->load_tags->setEnabled(cur_repo.isEmpty() || !loading_keys.count(cache_key(cur_repo)));
    QString repo = cache_repo(res.key);
    bool is_current = !repo.isEmpty() && repo == cur_repo;
    if(!res.err.isEmpty())
    {
        if(auto it = tags.find(res.key);it != tags.end() && it->second.isEmpty())
            tags.erase(it),dates.erase(res.key);
        if(auto it = repo_items.find(repo);it != repo_items.end())
        {
            QSignalBlocker block(ui->github_tree);
            qDeleteAll(it->second->takeChildren());
            it->second->setData(0,RolePopulatedKey,QVariant());
            it->second->setChildIndicatorPolicy(QTreeWidgetItem::ShowIndicator);
        }
        if(is_current)
            pending_fdh_uri.clear(),ui->tag_date->setText("Unavailable");
        return void(QMessageBox::critical(this,"ERROR",res.err));
    }
    if(!res.has_data)
    {
        if(auto it = repo_items.find(repo);it != repo_items.end() && it->second->data(0,RolePopulatedKey).toString() != res.key)
        {
            QSignalBlocker block(ui->github_tree);
            qDeleteAll(it->second->takeChildren());
            it->second->setChildIndicatorPolicy(QTreeWidgetItem::ShowIndicator);
        }
        if(res.auto_load_if_missing && !repo.isEmpty())
            reload_repo(repo);
        return;
    }

    tags[res.key] = std::move(res.tags);
    dates[res.key] = std::move(res.date);
    for(auto& e : res.entries)
    {
        QString dkey = res.key+"\n"+e.tag;
        notes[dkey] = std::move(e.note);
        assets[dkey] = std::move(e.assets);
    }
    catalog_entries[res.key] = std::move(res.entries);

    if(!repo.isEmpty())
        render_repo_children(repo,res.key);
    if(!is_current)
        return;
    if(auto* ds = !cur_tag.isEmpty() ? find_dataset_item(repo,cur_tag) : nullptr)
        select_dataset_item(ds);
    if(!pending_fdh_uri.isEmpty())
        QTimer::singleShot(0,this,[this,uri = pending_fdh_uri]()
        {
            if(uri == pending_fdh_uri)
                open_fdh_uri(uri);
        });
}

void FiberDataHub::populate_repo_children(const QString& repo,bool auto_load_if_missing)
{
    auto it = repo_items.find(repo);
    if(it == repo_items.end() || !fetch_github)
        return;
    QTreeWidgetItem* ritem = it->second;
    QString key = cache_key(repo);
    if(ritem->data(0,RolePopulatedKey).toString() == key)
    {
        if(repo == cur_repo)
            ui->tag_date->setText(dates[key].isEmpty() ? "Loading..." : "Last sync:"+dates[key]);
        return;
    }
    if(catalog_entries.count(key))
        return render_repo_children(repo,key);

    if(loading_keys.count(key))
    {
        if(auto_load_if_missing)
        {
            if(ritem->childCount() == 0)
            {
                QSignalBlocker block(ui->github_tree);
                add_loading_item(ritem);
            }
            // Promote any queued disk-cache job for this repo to the front of the worker queue
            std::lock_guard<std::mutex> lock(worker_mtx);
            auto jit = std::find_if(worker_jobs.begin(),worker_jobs.end(),[&](const auto& j){return j.first == key;});
            if(jit != worker_jobs.end())
                std::rotate(worker_jobs.begin(),jit,std::next(jit));
        }
        if(repo == cur_repo)
            ui->tag_date->setText("Loading...");
        return;
    }

    QString path = cache_file(key);
    if(QFile::exists(path))
    {
        loading_keys.insert(key);
        if(auto_load_if_missing)
        {
            QSignalBlocker block(ui->github_tree);
            qDeleteAll(ritem->takeChildren());
            add_loading_item(ritem);
        }
        if(repo == cur_repo)
            ui->tag_date->setText("Loading...");
        const auto& src = current_source();
        uint64_t gen = catalog_gen[key];
        enqueue_worker(key,[this,key,path,src_id = src.id,src_type = src.type,
                            is_restricted = repo.contains("restricted"),auto_load_if_missing,gen](void)
        {
            QFile f(path);
            auto root = f.open(QFile::ReadOnly) ? QJsonDocument::fromJson(f.readAll()).object() : QJsonObject();
            parsed_catalog res;
            res.key = key;
            res.gen = gen;
            res.auto_load_if_missing = auto_load_if_missing;
            if(root.contains("tags"))
            {
                res.has_data = true;
                res.date = root.value("date").toString();
                res.tags = root.value("tags").toArray();
                res.entries = aggregate_tags(res.tags,src_id,src_type,is_restricted);
            }
            auto out = std::make_shared<parsed_catalog>(std::move(res));
            QMetaObject::invokeMethod(this,[this,out](void){apply_parsed_catalog(std::move(*out));},Qt::QueuedConnection);
        },auto_load_if_missing);
        return;
    }

    if(auto_load_if_missing)
        reload_repo(repo);
}

void FiberDataHub::reload_repo(const QString& repo)
{
    if(repo.isEmpty() || !repo_items.count(repo) || !fetch_github)
        return;
    const auto& src = current_source();
    QString key = cache_key(repo);
    bool is_restricted = repo.contains("restricted");
    uint64_t gen = ++catalog_gen[key];
    loading_keys.insert(key);
    catalog_entries.erase(key);
    tags[key] = QJsonArray();
    dates[key] = QString();
    readmes.erase(key);
    {
        QSignalBlocker block(ui->github_tree);
        qDeleteAll(repo_items[repo]->takeChildren());
        repo_items[repo]->setData(0,RolePopulatedKey,QVariant());
        add_loading_item(repo_items[repo]);
    }
    if(repo == cur_repo)
        ui->tag_date->setText("Loading...");
    ui->load_tags->setEnabled(false);
    if(is_restricted || src.type == "github_releases")
    {
        QString url = github_api_base()+"/repos/"+repo+"/releases";
        static const int per_page[] = {64,32,16,8,4};
        int page_size = per_page[std::clamp(github_api_rate_limit/15,0,4)];
        return QTimer::singleShot(0,this,[this,url,key,gen,page_size](){loadTags(QUrl(url),key,gen,QJsonArray(),page_size);});
    }
    if(src.type == "flat_http")
    {
        QString url = src.base+"/"+repo+"/index.json";
        tipl::out() << "loading " << url.toStdString();
        return get_first({url},[this,key,gen](QByteArray data,QString err)
        {
            finish_catalog({key,std::move(err),gen,std::move(data),{}});
        },[](const QByteArray& d){auto t = d.trimmed();return t.startsWith('{') && t.endsWith('}');});
    }
    finish_catalog({key,"Unsupported Fiber Data Hub source: "+src.type,gen,{},{}});
}

void FiberDataHub::on_load_tags_clicked()
{
    if(!repo_items.count(cur_repo))
        return;
    reload_repo(cur_repo); // before expanding, which would otherwise load the repo a second time
    repo_items[cur_repo]->setExpanded(true);
}

QString showQNetworkReplyError(QNetworkReply* reply)
{
    int http_error = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
    if(http_error == 404 && reply->url().path().contains("/data-restricted/"))
        http_error = 403; // GitHub returns 404 for unauthorized private repos
    if(http_error)
        return QMap<int, QString>({
            {301, "Moved Permanently - The requested resource has been permanently moved to a new location."},
            {302, "Found - The requested resource resides temporarily under a different URI."},
            {304, "Not Modified - The server has fulfilled the request, but the document has not been modified."},
            {400, "Bad Request - The request was invalid."},
            {401, "Unauthorized - Valid authentication credentials are required."},
            {403, "Permission Needed - The resource requires access permission."},
            {404, "Not Found - The requested resource was not found."},
            {405, "Method Not Allowed - The request method is not supported for the requested resource."},
            {408, "Request Timeout - The server timed out waiting for the request."},
            {500, "Internal Server Error - The server encountered an unexpected condition."},
            {502, "Bad Gateway - The server received an invalid response from an upstream server."},
            {503, "Service Unavailable - The server is currently unable to handle the request."},
            {504, "Gateway Timeout - The server did not receive a timely response from an upstream server."},
                                      }).value(http_error,"error code: " + QString::number(http_error));

    return reply->errorString();
}

void FiberDataHub::update_rate_limit(QSharedPointer<QNetworkReply> reply)
{
    if(reply->rawHeader("X-RateLimit-Remaining").toInt() == 0)
        return;
    tipl::out() << "api rate limit: " << (github_api_rate_limit = reply->rawHeader("X-RateLimit-Remaining").toInt());
}
void FiberDataHub::loadTags(QUrl url,QString key,uint64_t gen,QJsonArray array,int per_page)
{
    if(gen != catalog_gen[key])
        return;
    bool is_restricted = key.contains("restricted");
    static int retryCount = 0;
    {
        QUrlQuery q(url.query());
        q.removeAllQueryItems("per_page");
        q.addQueryItem("per_page",is_restricted ? "64" : QString::number(per_page));
        url.setQuery(q);
    }

    if(QString repo = cache_repo(key);!array.isEmpty() && !repo.isEmpty() && repo == cur_repo)
        ui->tag_date->setText(QString("Loading (%1)...").arg(array.size()));

    tipl::out() << "loading " << url.toString().toStdString();
    auto reply = main_window.get(url);
    connect(reply.get(),&QNetworkReply::finished,this,[this,reply,url,key,gen,is_restricted,array,per_page]() mutable
    {
        if(gen != catalog_gen[key])
            return reply.reset();
        if(reply->error() != QNetworkReply::NoError)
        {
            int status = reply->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt();
            if(status != 401 && status != 404 && status != 403 && retryCount < 5)
            {
                reply.reset();
                return QTimer::singleShot((2 << retryCount)*1000,this,[this,url,key,gen,array,per_page]()
                {
                    ++retryCount;
                    loadTags(url,key,gen,array,per_page);
                });
            }
            QString err = showQNetworkReplyError(reply.get());
            reply.reset();
            return finish_catalog({key,std::move(err),gen,{},{}});
        }

        auto doc = QJsonDocument::fromJson(reply->readAll());
        if(!doc.isArray())
        {
            reply.reset();
            return finish_catalog({key,"Invalid response format",gen,{},{}});
        }
        update_rate_limit(reply);
        retryCount = 0;
        for(const auto& release : doc.array())
            array.append(release);

        static const QRegularExpression next_re("<([^>]+)>; rel=\"next\"");
        auto m = next_re.match(reply->rawHeader("Link"));
        reply.reset();
        if(QUrl nextPg(m.captured(1));m.hasMatch() && nextPg.isValid())
        {
            if(is_restricted)
                nextPg.setPath(url.path()); // keep /repos/data-restricted/... so MainWindow::get() still attaches access_token
            int delay = github_api_rate_limit < 20 ? 5000 : github_api_rate_limit < 40 ? 1000 : 0;
            return QTimer::singleShot(delay,this,[this,nextPg,key,gen,array,per_page]()
            {
                loadTags(nextPg,key,gen,array,per_page);
            });
        }
        finish_catalog({key,{},gen,{},std::move(array)});
    });
}


void FiberDataHub::loadFiles()
{
    bool is_restricted = cur_repo.contains("restricted");
    ui->github_release_files->setSortingEnabled(false);
    ui->github_release_files->setUpdatesEnabled(false);
    clear_file_view();

    QStringList units = {" b", " kb", " mb", " gb"};
    foreach (const QJsonValue& asset,assets[dataset_key(cur_repo,cur_tag)])
    {
        QJsonObject assetObject = asset.toObject();
        QString link = asset_url(assetObject,is_restricted);
        if(link.isEmpty())
            continue;
        size_t size = assetObject.value("size").toInteger();
        int i = 0;
        while (size >= 1024 && i < units.size() - 1)
        {
            size /= 1024;
            i++;
        }
        int row = ui->github_release_files->rowCount();
        auto file_name = assetObject.value("name").toString();
        ui->github_release_files->insertRow(row);
        ui->github_release_files->setItem(row, 0, new QTableWidgetItem(file_name));
        ui->github_release_files->setItem(row, 1, new QTableWidgetItem(QString::number(size)+units[i]));
        ui->github_release_files->setItem(row, 2, new QTableWidgetItem(assetObject.value("created_at").toString()));
        ui->github_release_files->setItem(row, 3, new QTableWidgetItem(QString::number(assetObject.value("download_count").toInteger())));
        ui->github_release_files->setItem(row, 4, new QTableWidgetItem(link));
        ui->github_release_files->item(row,1)->setData(Qt::UserRole, assetObject.value("size").toInteger()); // Save the original size
        if(file_name.contains(".tsv"))
        {
            ui->github_release_note->addTab(new QWidget(ui->github_release_note),file_name.remove(".tsv"));
            github_tsv_link.push_back(link);
        }
    }
    downloads.on_progress(QString());
    ui->github_release_files->sortByColumn(0,Qt::AscendingOrder);
    ui->github_release_files->setUpdatesEnabled(true);
    ui->github_release_files->resizeColumnToContents(0);
    ui->github_release_files->resizeColumnToContents(1);
    ui->github_release_files->resizeColumnToContents(2);
    ui->github_release_files->setColumnWidth(3,50);
    ui->github_release_files->setSortingEnabled(true);

    ui->file_count->setText(QString("%1 files").arg(ui->github_release_files->rowCount()));
    if(!ui->widget_12->isVisible())
    {
        ui->widget_12->setVisible(true);
        auto sz = ui->splitter_2->sizes();
        if(sz.size() == 2 && sz[1] == 0)
        {
            int h = sz[0] > 0 ? sz[0] : ui->splitter_2->height();
            ui->splitter_2->setSizes({h/2,h-h/2});
        }
    }

}


void FiberDataHub::on_github_release_note_currentChanged(int index)
{
    if(index && index < github_tsv_link.size())
    {

        if(!github_tsv_link[index].isEmpty())
        {
            tipl::out() << "downloading " << github_tsv_link[index].toStdString().c_str();
            auto reply = main_window.get(github_tsv_link[index]);
            QEventLoop loop;
            QObject::connect(reply.get(), &QNetworkReply::finished, this, [&loop, this, reply, index]()
            {
                loop.quit();
                if (reply->error() == QNetworkReply::NoError &&
                    index < github_tsv_link.size() &&
                    !github_tsv_link[index].isEmpty())
                {
                    github_tsv_link[index].clear();
                    auto tableWidget = new QTableWidget(ui->github_release_note->widget(index));
                    auto layout = new QVBoxLayout(ui->github_release_note->widget(index));
                    layout->addWidget(tableWidget);

                    QString data = reply->readAll();
                    QStringList rows = data.split("\n");
                    while(rows.count() && rows.back().isEmpty())
                        rows.pop_back();
                    QStringList headers = rows.takeFirst().split("\t");
                    tableWidget->setRowCount(rows.size());
                    tableWidget->setColumnCount(headers.size());
                    tableWidget->setHorizontalHeaderLabels(headers);

                    for (int i = 0; i < rows.size(); ++i) {
                        QStringList cols = rows.at(i).split("\t");
                        for (int j = 0; j < cols.size(); ++j) {
                            QTableWidgetItem* item = new QTableWidgetItem;
                            bool ok;
                            double val = cols.at(j).toDouble(&ok);
                            if (ok)
                                item->setData(Qt::DisplayRole, val);
                            else
                                item->setText(cols.at(j));
                            tableWidget->setItem(i, j, item);
                        }
                    }
                    tableWidget->setSortingEnabled(true);
                }
            });
            loop.exec();

        }
    }
}


void FiberDataHub::activate_dataset_item(QTreeWidgetItem* item)
{
    if(!item || item->data(0,RoleItemType).toInt() != ItemDataset)
        return;
    cur_repo = item->data(0,RoleRepoId).toString();
    cur_tag = item->data(0,RoleTag).toString();
    QString key = cache_key(cur_repo);
    ui->tag_date->setText(dates[key].isEmpty() ? "Loading..." : "Last sync:"+dates[key]);
    QString title = item->text(3);
    ui->github_repo_title->setText(title.isEmpty() ? (cur_repo + "/" + cur_tag) : title);
    auto content = notes[dataset_key(cur_repo,cur_tag)].split('\n');
    if(!content.empty() && !title.isEmpty() && content[0].contains(title))
        content.remove(0);
    ui->github_note->setMarkdown(content.join('\n'));
    ui->github_release_note->setCurrentIndex(0);
    loadFiles();
    on_github_release_files_itemSelectionChanged();
}

void FiberDataHub::on_github_tree_itemExpanded(QTreeWidgetItem* item)
{
    if(!item || !fetch_github)
        return;
    if(item->data(0,RoleItemType).toInt() == ItemRepo)
        populate_repo_children(item->data(0,RoleRepoId).toString(),true);
}

void FiberDataHub::on_github_tree_currentItemChanged(QTreeWidgetItem* current,QTreeWidgetItem* /*previous*/)
{
    if(!current || !fetch_github)
        return;
    int type = current->data(0,RoleItemType).toInt();
    if(type == ItemDataset)
        return activate_dataset_item(current);

    cur_tag.clear();
    clear_file_view();
    ui->widget_12->setVisible(false);
    if(type == ItemRepo)
    {
        cur_repo = current->data(0,RoleRepoId).toString();
        QString acct = current->data(0,RoleAccountId).toString();
        QString rnote = current->data(0,RoleRepoNote).toString();
        QString anote = account_meta[acct].note;
        ui->github_repo_title->setText(rnote.isEmpty() ? cur_repo : QString("%1 (%2)").arg(cur_repo,rnote));
        QStringList md;
        if(!anote.isEmpty())
            md << anote;
        if(!rnote.isEmpty())
            md << ("Scope: " + rnote);
        md << "\nExpand this repository in the left tree to browse datasets, or click **Sync** to refresh.";
        populate_repo_children(cur_repo,true); // also shows its sync date
        ui->load_tags->setEnabled(!loading_keys.count(cache_key(cur_repo)));
        show_node_readme(cur_repo,md.join("\n\n"));
        ui->github_release_note->setCurrentIndex(0);
        on_github_release_files_itemSelectionChanged();
        return;
    }
    if(type == ItemAccount)
    {
        QString acct = current->data(0,RoleAccountId).toString();
        QString lbl = current->data(0,RoleAccountLabel).toString();
        QString note = current->data(0,RoleAccountNote).toString();
        ui->github_repo_title->setText(lbl.compare(acct,Qt::CaseInsensitive) == 0 ? acct : QString("%1 (%2)").arg(lbl,acct));
        QStringList md;
        if(!note.isEmpty())
            md << note;
        QStringList repos_md;
        for(int i = 0;i < current->childCount();++i)
        {
            auto* ch = current->child(i);
            QString rid = ch->data(0,RoleRepoId).toString();
            QString rn = ch->data(0,RoleRepoNote).toString();
            repos_md << (rn.isEmpty() ? ("- `" + rid + "`") : QString("- `%1` — %2").arg(rid,rn));
        }
        if(!repos_md.isEmpty())
            md << ("### Repositories\n" + repos_md.join("\n"));
        show_node_readme(acct,md.isEmpty() ? welcome_md : md.join("\n\n"));
        ui->github_release_note->setCurrentIndex(0);
        ui->tag_date->clear();
        on_github_release_files_itemSelectionChanged();
    }
}

void FiberDataHub::on_dataset_filter_textChanged(const QString& text)
{
    apply_tree_filter(text);
}

void FiberDataHub::apply_tree_filter(const QString& text)
{
    QString q = text.trimmed();
    if(q.isEmpty() && !filter_active)
        return;
    QSignalBlocker block(ui->github_tree);
    if(q.isEmpty())
    {
        for(const auto& [acct,aitem] : account_items)
        {
            aitem->setHidden(false);
            aitem->setExpanded(true);
            for(int i = 0;i < aitem->childCount();++i)
            {
                auto* ritem = aitem->child(i);
                ritem->setHidden(false);
                if(filter_active)
                    ritem->setExpanded(saved_expanded_repos.count(ritem->data(0,RoleRepoId).toString()) > 0);
                for(int j = 0;j < ritem->childCount();++j)
                    ritem->child(j)->setHidden(false);
            }
        }
        filter_active = false;
        saved_expanded_repos.clear();
        return;
    }

    if(!filter_active)
    {
        saved_expanded_repos.clear();
        for(const auto& [rid,ritem] : repo_items)
            if(ritem->isExpanded())
                saved_expanded_repos.insert(rid);
        filter_active = true;
    }

    for(const auto& [acct,aitem] : account_items)
    {
        bool acct_hit = acct.contains(q,Qt::CaseInsensitive)
            || aitem->data(0,RoleAccountLabel).toString().contains(q,Qt::CaseInsensitive)
            || aitem->data(0,RoleAccountNote).toString().contains(q,Qt::CaseInsensitive);
        bool any_repo = false;
        for(int i = 0;i < aitem->childCount();++i)
        {
            auto* ritem = aitem->child(i);
            bool repo_hit = acct_hit
                || ritem->data(0,RoleRepoId).toString().contains(q,Qt::CaseInsensitive)
                || ritem->data(0,RoleRepoNote).toString().contains(q,Qt::CaseInsensitive);
            bool any_ds = false;
            for(int j = 0;j < ritem->childCount();++j)
            {
                auto* ditem = ritem->child(j);
                if(ditem->data(0,RoleItemType).toInt() != ItemDataset)
                {
                    ditem->setHidden(!repo_hit);
                    continue;
                }
                bool ds_hit = repo_hit
                    || ditem->text(0).contains(q,Qt::CaseInsensitive)
                    || ditem->text(3).contains(q,Qt::CaseInsensitive);
                ditem->setHidden(!ds_hit);
                if(ds_hit)
                    any_ds = true;
            }
            bool show_repo = repo_hit || any_ds;
            ritem->setHidden(!show_repo);
            if(any_ds && !repo_hit)
                ritem->setExpanded(true);
            if(show_repo)
                any_repo = true;
        }
        bool show_acct = acct_hit || any_repo;
        aitem->setHidden(!show_acct);
        if(show_acct)
            aitem->setExpanded(true);
    }
}

void FiberDataHub::on_browseDownloadDir_clicked()
{
    QString filename =
        QFileDialog::getExistingDirectory(this,"Browse Download Directory",
                                          ui->download_dir->text());
    if ( filename.isEmpty() )
        return;
    ui->download_dir->setText(filename);
}


void FiberDataHub::on_github_release_files_itemSelectionChanged()
{
    int selectedRows = ui->github_release_files->selectionModel()->selectedRows().size();
    bool downloading = downloads.busy(cur_repo);
    ui->github_release_files->setColumnWidth(3,50);
    ui->github_download->setEnabled(downloading || selectedRows > 0);
    if(selectedRows == 1 && ui->github_release_files->currentRow() >= 0)
    {
        auto file_name = ui->github_release_files->item(ui->github_release_files->currentRow(),0)->text();
        ui->github_open_file->setText(QString("Open %1").arg(file_name));
        ui->github_open_file->setVisible(true);
        ui->github_open_file_mode->setVisible(true);
        ui->github_open_file_mode->clear();
        ui->github_open_file_mode->addItem("O1: View Image");
        ui->github_open_file_mode->addItem(file_name.endsWith(".src.gz") || file_name.endsWith(".sz") ? "T2: Reconstruction": "T3: Fiber Tracking");
        ui->github_open_file_mode->setCurrentIndex(file_name.endsWith(".nii.gz") || file_name.endsWith(".nii") ? 0 : 1 );
        if(file_name.endsWith(".db.fz") || file_name.endsWith(".db.fib.gz") || file_name.endsWith(".dz"))
        {
            ui->github_open_file_mode->addItems({"C2: View Database","C3: Correlational Tracking"});
            ui->github_open_file_mode->setCurrentIndex(2);
        }
    }
    else
    {
        ui->github_open_file->setVisible(false);
        ui->github_open_file_mode->setVisible(false);
    }
    ui->github_download->setText(downloading ? QString("Cancel") :
                                 selectedRows > 0 ? QString("Download %1 File(s)...").arg(selectedRows) : QString("Download"));
    ui->file_count->setText(QString("%1/%2 files").arg(selectedRows).arg(ui->github_release_files->rowCount()));
}


void FiberDataHub::on_github_select_all_clicked()
{
    ui->github_release_files->selectAll();
}


void FiberDataHub::on_github_download_clicked()
{
    QString repo = cur_repo;
    if(downloads.busy(repo))
        return downloads.cancel(repo);
    downloads.clear_finished();
    download_selected();
}

void FiberDataHub::download_selected(void)
{
    QString repo = cur_repo;
    for(const auto& index : ui->github_release_files->selectionModel()->selectedRows())
        downloads.add(repo,ui->github_release_files->item(index.row(),4)->text(),
                      ui->download_dir->text() + "/" + ui->github_release_files->item(index.row(),0)->text(),ui->download_overwrite->isChecked());
    ui->github_release_files->clearSelection(); // the selection color would hide the progress bars
    downloads.next();
}


void FiberDataHub::on_github_select_matching_clicked()
{
    tipl::progress p("select matching");
    QString pattern = QInputDialog::getText(this, "Select Matching", "Enter a sub text (fib.gz), wild card (*.fib.gz) or regex pattern:");
    if (pattern.isEmpty())
        return;
    Qt::MatchFlag flags = Qt::MatchContains;
    if(pattern.contains("*"))
        flags = Qt::MatchWildcard;
    else
    if(pattern.contains(QRegularExpression("[.^$|()\\[\\]{}*+?\\\\]")))
    {
        QRegularExpression regex(pattern);
        if (regex.isValid())
            flags = Qt::MatchRegularExpression;
        else
        {
            QMessageBox::critical(this,"ERROR","Invalid regular expression pattern");
            return;
        }
    }
    QList<QTableWidgetItem*> items = ui->github_release_files->findItems(pattern, flags);
    ui->github_release_files->blockSignals(true);
    ui->github_release_files->clearSelection();
    for (int i = 0; p(i, items.size()); ++i)
        ui->github_release_files->setRangeSelected(QTableWidgetSelectionRange(items[i]->row(), 0, items[i]->row(), ui->github_release_files->columnCount() - 1), true);
    ui->github_release_files->blockSignals(false);
    on_github_release_files_itemSelectionChanged();
}





void FiberDataHub::on_github_open_file_clicked()
{
    auto row = ui->github_release_files->currentRow();
    if(row < 0)
        return;
    QDir dir(QStandardPaths::writableLocation(QStandardPaths::TempLocation) + "/" + cur_tag);
    if (!dir.exists() && !dir.mkpath("."))
        return QMessageBox::critical(this,"ERROR","cannot create a temporary directory to store file"),void();

    QString filePath = dir.path()+ "/" + ui->github_release_files->item(row, 0)->text();
    auto git_open = [this,filePath,mode = ui->github_open_file_mode->currentIndex()](void) // mode now: a deferred open must not see a later selection
    {
        if(filePath.endsWith(".nii.gz") || filePath.endsWith(".nii") ||
           filePath.endsWith(".fib.gz") || filePath.endsWith(".fz") || filePath.endsWith(".dz"))
        {

            if(mode == 0)
                main_window.loadNii(QStringList() << filePath);
            else
            if(mode == 1)
                main_window.loadFib(filePath);
            else
            if(mode > 1) // open db
            {
                auto database = std::make_shared<group_connectometry_analysis>();
                tipl::progress prog("reading connectometry db");
                if(!database->load_database(filePath.toStdString().c_str()))
                {
                    QMessageBox::critical(this,"ERROR",database->error_msg.c_str());
                    return;
                }
                if(mode == 2)
                {
                    auto db = new db_window(&main_window,database);
                    db->setWindowTitle(filePath);
                    db->setAttribute(Qt::WA_DeleteOnClose);
                    db->show();
                }
                else
                {
                    auto group_cnt = new group_connectometry(&main_window,database,filePath);
                    group_cnt->setWindowTitle(filePath);
                    group_cnt->setAttribute(Qt::WA_DeleteOnClose);
                    group_cnt->show();
                }
            }
        }
        else
        {
            if(mode == 0)
                main_window.loadNii(QStringList() << filePath);
            else
                main_window.openFile(QStringList() << filePath);
        }
    };


    qint64 bytesTotal = ui->github_release_files->item(row, 1)->data(Qt::UserRole).toLongLong();
    if (QFile::exists(filePath) && !ui->download_overwrite->isChecked())
    {
        git_open();
        return;
    }
    tipl::out() << "download file to " << filePath.toStdString();
    QProgressDialog progressDialog("Downloading...", "Cancel", 0, 100, this);
    progressDialog.setModal(true);
    progressDialog.show();
    auto reply = main_window.get(ui->github_release_files->item(row, 4)->text());
    QObject::connect(&progressDialog,&QProgressDialog::canceled,reply.get(),&QNetworkReply::abort);
    QEventLoop loop;
    QString error;
    bool done = false;
    download_to_file(reply.get(),filePath,[&](qint64 received,qint64 total)
    {
        if(total <= 0)
            total = bytesTotal;
        if(total > 0)
            progressDialog.setValue(int(received*100/total));
    },[&](bool ok,QString e){done = ok,error = e;loop.quit();});
    if(!reply->isFinished()) // already finished if the file could not be opened
        loop.exec();
    progressDialog.close();
    if(done)
        QTimer::singleShot(0, this, [git_open](){git_open();});
    else if(!error.isEmpty())
        QMessageBox::critical(this, "ERROR", error);
}

bool register_fdh_protocol(bool force)
{
#ifdef Q_OS_WIN
    QSettings reg("HKEY_CURRENT_USER\\Software\\Classes\\fdh",QSettings::NativeFormat);
    QString exe = QDir::toNativeSeparators(QCoreApplication::applicationFilePath());
    if(!force)
    {
        QString cur = reg.value("shell/open/command/Default").toString().trimmed();
        QString cur_exe = cur.startsWith('"') ? cur.section('"',1,1) : cur.section(' ',0,0);
        if(!cur_exe.isEmpty() && QFileInfo::exists(cur_exe))
            return true; // preserve an existing valid installation unless explicitly re-registered
    }
    reg.setValue("Default","URL:Fiber Data Hub Protocol");
    reg.setValue("URL Protocol","");
    reg.setValue("shell/open/command/Default","\""+exe+"\" --open-fdh \"%1\"");
    reg.sync();
    return reg.status() == QSettings::NoError;
#elif defined(Q_OS_LINUX)
    if(!force)
        return true;
    QString app_dir = QStandardPaths::writableLocation(QStandardPaths::GenericDataLocation)+"/applications";
    if(!QDir().mkpath(app_dir))
        return false;
    QFile desktop(app_dir+"/dsi-studio-fdh.desktop");
    if(!desktop.open(QFile::WriteOnly|QFile::Truncate))
        return false;
    desktop.write("[Desktop Entry]\nType=Application\nName=DSI Studio\nExec=\""+QCoreApplication::applicationFilePath().toUtf8()+
                  "\" --open-fdh %u\nTerminal=false\nNoDisplay=true\nMimeType=x-scheme-handler/fdh;\n");
    desktop.close();
    return QProcess::execute("xdg-mime",{"default","dsi-studio-fdh.desktop","x-scheme-handler/fdh"}) == 0;
#else
    (void)force;
    return true;
#endif
}

void FiberDataHub::open_fdh_uri(const QString& raw_uri)
{
    if(fdh_uri_busy)
        return;
    if(!initialize())
        return void(QMessageBox::warning(this,"Fiber Data Hub",QString::fromStdString(error_msg)));

    auto fail = [this](const QString& msg){QMessageBox::warning(this,"Fiber Data Hub",msg);};

    // fdh://<org>/<repo>[/<physical_tag>[/<file>]], matched exactly against the public catalog
    QString raw = raw_uri.trimmed();
    QStringList seg = raw.mid(6).split('/',Qt::SkipEmptyParts);
    if(!raw.startsWith("fdh://",Qt::CaseInsensitive) || seg.size() < 2 || seg.size() > 4)
        return fail("Unsupported fdh:// link format.");
    for(auto& each : seg)
        each = QUrl::fromPercentEncoding(each.toUtf8());

    QString repo = seg[0].toLower()+"/"+seg[1];
    if(repo.contains("restricted") || !repo_items.count(repo))
        return fail("Repository is not in the public Fiber Data Hub catalog: "+repo);

    bool refreshed = (raw == std::exchange(pending_fdh_uri,{}));
    select_repo_item(repo);
    if(!refreshed && !dates[cache_key(repo)].isEmpty())
        reload_repo(repo);
    if(loading_keys.count(cache_key(repo)) || dates[cache_key(repo)].isEmpty()) // the catalog is loading: apply_parsed_catalog() reopens the link
        return void(pending_fdh_uri = raw);
    if(seg.size() == 2)
        return;
    auto* ds = find_dataset_item(repo,QString(seg[2]).remove(split_tag));
    if(!ds)
        return fail("Dataset tag not found in "+repo+": "+seg[2]);
    if(seg.size() == 3)
        return select_dataset_item(ds);

    // a table or data file, matched against the catalog for its link, size, and sha256
    const QString& file = seg[3];
    bool is_tsv = file.endsWith(".tsv",Qt::CaseInsensitive);
    if(!is_tsv && !tipl::ends_with(file.toLower().toStdString(),{".fz",".fib.gz",".sz",".src.gz",".nii.gz",".nii",".dz"}))
        return fail("Unsupported or disallowed file type for fdh:// link: "+file);

    QString link,expected_sha256;
    qint64 expected_size = 0;
    for(const auto& release : tags[cache_key(repo)])
        if(auto rel = release.toObject();rel.value("tag_name").toString() == seg[2])
            for(const auto& each : rel.value("assets").toArray())
                if(auto asset = each.toObject();asset.value("name").toString() == file)
                {
                    link = asset_url(asset,false);
                    expected_size = asset.value("size").toInteger();
                    expected_sha256 = asset.value("sha256").toString().toLower();
                }
    if(link.isEmpty())
        return fail("File not found in the catalog or not on the current source ("+current_source().name+"): "+repo+"/"+seg[2]+"/"+file);

    select_dataset_item(ds); // lists the files and adds a tab per .tsv
    if(is_tsv)
    {
        for(size_t t = 1;t < github_tsv_link.size();++t)
            if(github_tsv_link[t] == link)
                return ui->github_release_note->setCurrentIndex(int(t));
        return fail("Table tab not available for "+file);
    }

    // always download fresh into the temp folder and verify size and sha256
    QString local_path = QStandardPaths::writableLocation(QStandardPaths::TempLocation)+"/fdh_uri_cache/"+repo+"/"+seg[2]+"/"+file;
    if(QFile::exists(local_path) && !QFile::remove(local_path))
        return fail("Cannot overwrite cached file: "+local_path);
    std::string err;
    fdh_uri_busy = true; // download_file processes events: a link arriving meanwhile is dropped
    bool ok = download_file(("fdh://"+repo+"/"+seg[2]+"/"+file).toStdString(),std::filesystem::path(local_path.toStdWString()),err,false); // fails over across the sources
    fdh_uri_busy = false;
    if(!ok)
        return void(QMessageBox::critical(this,"ERROR",QString::fromStdString(err)));

    QFileInfo fi(local_path);
    bool valid = fi.exists() && (expected_size <= 0 || fi.size() == expected_size);
    if(valid && expected_sha256.size() == 64)
    {
        QFile f(local_path);
        QCryptographicHash h(QCryptographicHash::Sha256);
        valid = f.open(QFile::ReadOnly) && h.addData(&f) && QString::fromLatin1(h.result().toHex()) == expected_sha256;
    }
    if(!valid)
        return QFile::remove(local_path),fail("Downloaded file failed size or checksum verification.");

    QTimer::singleShot(0,&main_window,[&w = main_window,local_path](){w.openFile({local_path});});
}

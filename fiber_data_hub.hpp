#ifndef FIBER_DATA_HUB_HPP
#define FIBER_DATA_HUB_HPP

#include <QBrush>
#include <QComboBox>
#include <QFile>
#include <QJsonArray>
#include <QJsonObject>
#include <QLinearGradient>
#include <QMainWindow>
#include <QNetworkReply>
#include <QSettings>
#include <QSharedPointer>
#include <QStringList>
#include <QTableWidget>
#include <QTimer>
#include <QTreeWidget>
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "TIPL/tipl.hpp"

QString showQNetworkReplyError(QNetworkReply* reply);
QStringList fdh_source_urls(void); // SliceModel.cpp: blocks on the DNS lookup
void fdh_source_urls(QObject* parent,std::function<void(const QStringList&)> done); // SliceModel.cpp: without blocking
bool register_fdh_protocol(bool force);

// streams a reply (owned by the caller) to file_name chunk by chunk without blocking; done(ok,error) is called
// once at the end, with an empty error for a cancel (reply->abort()), and the partial file is removed unless ok
inline void download_to_file(QNetworkReply* reply,const QString& file_name,
                             std::function<void(qint64,qint64)> progress,std::function<void(bool,QString)> done)
{
    auto file = QSharedPointer<QFile>::create(file_name);
    if(!file->open(QFile::WriteOnly))
        return reply->abort(),done(false,"Failed to open file for writing");
    auto write = [=](void)
    {
        auto data = reply->readAll();
        if(file->write(data) != data.size())
            reply->abort();
    };
    QObject::connect(reply,&QNetworkReply::readyRead,reply,write);
    QObject::connect(reply,&QNetworkReply::downloadProgress,reply,progress);
    QObject::connect(reply,&QNetworkReply::finished,reply,[=](void)
    {
        write();
        bool write_failed = file->error() != QFile::NoError; // checked before close() resets it
        file->close();
        if(!write_failed && reply->error() == QNetworkReply::NoError)
            return done(true,QString());
        file->remove();
        done(false,write_failed ? QString("Failed to save file to disk") :
                   reply->error() == QNetworkReply::OperationCanceledError ? QString() : showQNetworkReplyError(reply));
    });
}

// downloads files 3 at a time with up to 5 tries each. a group (e.g. a repo) is canceled as a whole,
// a key (e.g. a table row) may cover several files, and finished files keep their bars until clear_finished()
struct download_queue
{
    struct item
    {
        QString group,key,url,file_name;
        float progress = 0.0f; // downloaded fraction, -1 for a failed file, 0 for a canceled one
        bool done = false;
        int retry = 0;
        QSharedPointer<QNetworkReply> reply; // null while queued
    };
    std::vector<item> items;
    QString error;
    bool running = false;
    QObject context; // owns the retry timers, so none fires after destruction

    std::function<QSharedPointer<QNetworkReply>(const QString& url)> get;
    std::function<void(const QString& key)> on_progress = [](const QString&){}; // an empty key means all keys
    std::function<void(void)> on_change = [](void){};
    std::function<void(const QString& error)> on_finished = [](const QString&){};

    ~download_queue(void)
    {
        on_progress = [](const QString&){}; // the owner's table may be gone
        for(auto each : std::vector<item>(items)) // abort removes partial files and calls back into items
            if(each.reply)
                each.reply->abort();
    }
    auto find(const QString& file_name)
    {
        return std::find_if(items.begin(),items.end(),[&](const auto& each){return each.file_name == file_name;});
    }
    bool busy(const QString& group) const
    {
        return std::any_of(items.begin(),items.end(),[&](const auto& each){return each.group == group && !each.done;});
    }
    QBrush brush(const QString& key) const
    {
        // fill from the left: blue for the downloaded fraction, red if any file failed
        float sum = 0.0f;
        size_t count = 0;
        bool failed = false;
        for(const auto& each : items)
            if(each.key == key)
                sum += each.progress,++count,failed = failed || each.progress < 0.0f;
        if(!count)
            return QBrush();
        float x = failed ? 1.0f : sum/float(count);
        QLinearGradient gradient(0,0,1,0);
        gradient.setCoordinateMode(QGradient::ObjectBoundingMode);
        gradient.setColorAt(x,failed ? QColor(244,160,160) : QColor(159,208,245));
        if(x < 1.0f)
            gradient.setColorAt(std::min(x+0.001f,1.0f),Qt::transparent);
        return gradient;
    }
    // paints the bar column of every row whose key column matches key (all rows for an empty key),
    // writing "finished/total" files into it if show_count
    void paint(QTableWidget* table,int key_column,int bar_column,const QString& key,bool show_count = false) const
    {
        for(int row = 0;row < table->rowCount();++row)
            if(auto row_key = table->item(row,key_column)->text();key.isEmpty() || row_key == key)
            {
                table->item(row,bar_column)->setBackground(brush(row_key));
                if(!show_count)
                    continue;
                auto total = std::count_if(items.begin(),items.end(),[&](const auto& each){return each.key == row_key;});
                auto done = std::count_if(items.begin(),items.end(),[&](const auto& each){return each.key == row_key && each.done && each.progress != 0.0f;});
                table->item(row,bar_column)->setText(total ? QString("%1/%2").arg(done).arg(total) : QString());
            }
    }
    void add(const QString& group,const QString& url,const QString& file_name,bool overwrite = false,QString key = QString())
    {
        if(find(file_name) != items.end())
            return;
        if(key.isEmpty())
            key = url;
        items.push_back({group,key,url,file_name});
        if(!overwrite && QFile::exists(file_name))
        {
            tipl::out() << file_name.toStdString() << " exists...skipping";
            items.back().progress = 1.0f;
            items.back().done = true;
        }
        on_progress(key);
    }
    void clear_finished(void)
    {
        items.erase(std::remove_if(items.begin(),items.end(),[](const auto& each){return each.done;}),items.end());
        on_progress(QString());
    }
    void cancel(const QString& group)
    {
        for(auto each : std::vector<item>(items)) // aborting calls back into items
            if(each.group == group && each.reply)
                each.reply->abort();
        for(auto& each : items) // canceled files stay, so the total count stays and the bar shows what finished
            if(each.group == group && !each.done)
                each.done = true,each.progress = 0.0f;
        if(std::all_of(items.begin(),items.end(),[](const auto& each){return each.done;}))
            running = false,error.clear();
        on_progress(QString());
        next();
    }
    void next(void)
    {
        auto it = std::find_if(items.begin(),items.end(),[](const auto& each){return !each.reply && !each.done;});
        if(it == items.end() ||
           std::count_if(items.begin(),items.end(),[](const auto& each){return bool(each.reply);}) >= 3) // 3 parallel downloads
        {
            if((running || !error.isEmpty()) && std::all_of(items.begin(),items.end(),[](const auto& each){return each.done;}))
                running = false,on_finished(std::exchange(error,QString()));
            return on_change();
        }

        running = true;
        QString file_name = it->file_name;
        tipl::out() << it->url.toStdString();
        it->reply = get(it->url);
        download_to_file(it->reply.get(),file_name,[this,file_name](qint64 received,qint64 total)
        {
            auto each = find(file_name);
            if(total > 0 && int(received*100/total) != int(each->progress*100))
                each->progress = float(received)/float(total),on_progress(each->key);
        },[this,file_name](bool ok,QString reply_error)
        {
            auto each = find(file_name);
            bool failed = !ok && !reply_error.isEmpty(),retry = failed && ++each->retry < 5;
            if(retry)
                tipl::warning() << reply_error.toStdString() << ", retrying " << each->url.toStdString();
            if(failed && !retry)
                error = reply_error;
            each->reply.reset(); // back to the queue unless done
            each->done = ok || (failed && !retry);
            each->progress = ok ? 1.0f : (each->done ? -1.0f : 0.0f);
            on_progress(each->key);
            QTimer::singleShot(retry ? 3000 : 0,&context,[this](void){next();});
        });
        next(); // start more until the parallel limit
    }
};


class MainWindow;
class QUrl;

namespace Ui {
class FiberDataHub;
}

class FiberDataHub : public QMainWindow
{
    Q_OBJECT
    MainWindow& main_window;
    Ui::FiberDataHub* ui;
    QSettings settings;
    struct hub_source_info
    {
        QString id,name,type,base;
    };
    struct account_meta_info
    {
        QString label,note;
        int order = 9999;
    };
    struct catalog_entry
    {
        QString tag,title,note;
        size_t subj_n = 0;
        QJsonArray assets;
    };
    struct catalog_input
    {
        QString key,err;
        uint64_t gen = 0;
        QByteArray raw_json;
        QJsonArray list;
    };
    struct parsed_catalog
    {
        QString key,date,err;
        uint64_t gen = 0;
        bool has_data = false,auto_load_if_missing = false;
        QJsonArray tags;
        std::vector<catalog_entry> entries;
    };
    std::vector<hub_source_info> hub_sources;
    std::map<QString,account_meta_info> account_meta;
    std::vector<QString> repo_list; // repo ids in sources.json order
    std::map<QString,QTreeWidgetItem*> account_items,repo_items;
    QComboBox* hub_source = nullptr;
    std::vector<QString> github_tsv_link;
    int github_api_rate_limit = 60;
    QString cur_repo,cur_tag,welcome_md,pending_fdh_uri;
    bool fetch_github = false,fdh_uri_busy = false,filter_active = false;
    std::set<QString> saved_expanded_repos,loading_keys;
    std::map<QString,uint64_t> catalog_gen;
    std::map<QString,QString> notes,dates,readmes;
    std::map<QString,QJsonArray> tags,assets;
    std::map<QString,std::vector<catalog_entry> > catalog_entries;
    std::mutex worker_mtx;
    std::condition_variable worker_cv;
    std::deque<std::pair<QString,std::function<void(void)> > > worker_jobs;
    bool worker_stop = false;
    std::thread worker_thread;
    bool initialize(void);
    const hub_source_info& current_source(void) const;
    QString github_api_base(void) const;
    QString cache_key(const QString& repo) const { return repo.contains("restricted") ? repo : current_source().id+":"+repo; }
    QString cache_repo(const QString& key) const { QString repo = key.section(':',-1); return cache_key(repo) == key ? repo : QString(); } // the repo of a current-source cache key
    QString dataset_key(const QString& repo,const QString& tag) const { return cache_key(repo)+"\n"+tag; }
    QString cache_file(const QString& key) const;
    QString asset_url(const QJsonObject& asset,bool is_restricted) const;
    void parse_accounts_meta(const QJsonObject& sources_root);
    QTreeWidgetItem* ensure_account_item(const QString& account);
    void add_repo_item(const QString& repo_id,const QString& raw_label,int order);
    void refresh_account_headers(void);
    static std::vector<catalog_entry> aggregate_tags(const QJsonArray& tag_list,const QString& src_id,const QString& src_type,bool is_restricted);
    void enqueue_worker(const QString& key,std::function<void(void)> fn,bool high_priority);
    void render_repo_children(const QString& repo,const QString& key);
    void apply_parsed_catalog(parsed_catalog&& res);
    void populate_repo_children(const QString& repo,bool auto_load_if_missing);
    void reload_repo(const QString& repo);
    void select_repo_item(const QString& repo);
    void select_dataset_item(QTreeWidgetItem* item);
    QTreeWidgetItem* find_dataset_item(const QString& repo,const QString& tag) const;
    void activate_dataset_item(QTreeWidgetItem* item);
    void clear_file_view(void);
    void apply_tree_filter(const QString& text);
    void get_first(QStringList urls,std::function<void(QByteArray,QString)> done,std::function<bool(const QByteArray&)> accept);
    void show_node_readme(const QString& id,const QString& fallback);
    void finish_catalog(catalog_input&& in);
    void loadTags(QUrl,QString,uint64_t,QJsonArray,int);
    void loadFiles(void);
    void update_rate_limit(QSharedPointer<QNetworkReply>);

    download_queue downloads; // grouped by repo, keyed by url
    void download_selected(void);

public:
    explicit FiberDataHub(MainWindow* parent);
    ~FiberDataHub();
    std::string error_msg;
    bool command(const std::vector<std::string>& cmd);
    void list_restricted_repos(void);
    void open_fdh_uri(const QString& raw_uri);

private slots:
    void on_load_tags_clicked();
    void on_github_tree_currentItemChanged(QTreeWidgetItem* current,QTreeWidgetItem* previous);
    void on_github_tree_itemExpanded(QTreeWidgetItem* item);
    void on_dataset_filter_textChanged(const QString& text);
    void on_browseDownloadDir_clicked();
    void on_github_release_files_itemSelectionChanged();
    void on_github_select_all_clicked();
    void on_github_download_clicked();
    void on_github_select_matching_clicked();
    void on_github_release_note_currentChanged(int index);
    void on_github_open_file_clicked();
};

#endif

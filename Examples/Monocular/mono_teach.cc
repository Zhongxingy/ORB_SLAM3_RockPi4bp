/**
 * mono_teach.cpp
 * 
 * 执行：./Examples/Monocular/mono_teach ./Vocabulary/ORBvoc.txt ./Examples/Monocular/Webcam.yaml
 */

#include "visual_path_saver.h"
#include "System.h"
#include<opencv2/imgproc.hpp>
#include "gpu_matcher.h"
#include<thread>
#include<mutex>			//互斥锁保护共享的数据
#include<queue>			//对列容器
#include<condition_variable>		//条件变量，实现线程间的通信
#include<atomic>		//原子变量，线程安全的基本类型
#include<chrono>		//milliseconds
#include<iostream>
#include<string>
#include<fstream>

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/Xatom.h>
#include <cstdio>

using namespace std;

class RawQueue{
	queue<pair<cv::Mat,double>> q;		//存<图像,时间戳>对的对列
	mutex mtxlock;						//互斥锁，保护对列不被两个线程同时操作
	condition_variable condvar;			//条件变量，用于线程间等待/通知
	const int MAX_SIZE = 3;				//对列最大长度，避免帧积压

	public:
		void push(cv::Mat img,double timestamp){
			unique_lock<mutex> lock(mtxlock);
			//检查对列
			if(q.size() >= MAX_SIZE){
				q.pop();		//队首元素出队
				cout << "raw queue is full,pop the first frame"<<endl;
			}
			q.push({img.clone(),timestamp});		//新帧需要克隆
			condvar.notify_one();		//通知等待的线程
			//互斥锁自动释放
		}
		
		bool pop(cv::Mat &img,double &timestamp,int timeout_ms = 10){			//&：内部修改影响外面
			unique_lock<mutex> lock(mtxlock);
			//等10ms，直到对列非空
			if(condvar.wait_for(lock,chrono::milliseconds(timeout_ms),[this]{return !q.empty();})){
				auto &item = q.front();			//取首
				img = item.first.clone();
				timestamp = item.second;
				
				q.pop();
				return true;
			}
			return false;
		}

		int size(){
			lock_guard<mutex> lock(mtxlock);
			return q.size();
		}
};

class ProcessedQueue{
	queue<pair<cv::Mat,double>> q;
	mutex mtxlock;
	condition_variable condvar;
	const  int MAX_SIZE = 4;

	public:
		void push(cv::Mat img,double timestamp){
			unique_lock<mutex> lock(mtxlock);
			if(q.size() >= MAX_SIZE){
				q.pop();
			}

			q.push({img.clone(),timestamp});
			condvar.notify_one();
		}

		bool pop(cv::Mat &img,double &timestamp,int timeout_ms = 10){
			unique_lock<mutex> lock(mtxlock);
			if(condvar.wait_for(lock, chrono::milliseconds(timeout_ms),[this]{return !q.empty();})){
				auto &item = q.front();
				img = item.first.clone();
				timestamp = item.second;
				q.pop();
				return true;
			}
			return false;
		}

		int size(){
			lock_guard<mutex> lock(mtxlock);
			return q.size();
		}
};

class SaveTaskQueue{
	queue<string> q;
	mutex mtxlock;
	condition_variable condvar;

	public:
		void push(string path){
			unique_lock<mutex> lock(mtxlock);
			q.push(path);
			condvar.notify_one();
		}

		bool pop(string &path,int timeout_ms = 100){
			unique_lock<mutex> lock(mtxlock);
			if(condvar.wait_for(lock,chrono::milliseconds(timeout_ms),[this]{return !q.empty();})){
				path = q.front();
				q.pop();
				return true;
			}
			return false;
		}
};

 //全局
RawQueue rawQueue;
ProcessedQueue processedQueue;
SaveTaskQueue saveQueue;

 atomic<bool> g_bexiting{false};
 
 ORB_SLAM3::System* g_pSLAM = nullptr;
 VisualPathSaver* g_pSaver = nullptr;
 cv::Mat g_latestRawFrame;
 cv::Mat g_latestProcessedFrame;
 atomic<int> g_QueueSize{0};
 atomic<double> g_avProgressTime{200};
 std::mutex g_frameMutex;

 void CaptureThread(){
	// Open camera
	cv::VideoCapture cap(4,cv::CAP_V4L2); 
	if(!cap.isOpened())
	{
		 cerr << "Error: Cannot open camera" << endl;
		 g_bexiting = true;
		 return;
	}
	
	cap.set(cv::CAP_PROP_FRAME_WIDTH, 320);
	cap.set(cv::CAP_PROP_FRAME_HEIGHT, 240);

	cout << "Capture thread started" << endl;

	double fps = cap.get(cv::CAP_PROP_FPS);
	if(fps <= 0) fps = 30;

	double baseTime = 0.0;			//基准时间
	int frameCount = 0;
	cv::Mat im;			// im是OpenCV的Mat类型（矩阵），用于存储图像		

	//Main Loop
	while(!g_bexiting){
		auto loop_start = chrono::steady_clock::now();
		cap >> im;
		if(im.empty())
		{
			cerr << "Error: Empty frame captured!" << endl;
			continue;
		}

		frameCount++;
		
		if(frameCount == 1 && baseTime == 0.0){
			baseTime = (double)cv::getTickCount() / cv::getTickFrequency();
		}

		double timestamp = baseTime + frameCount * 0.033;

		{
			std::lock_guard<std::mutex> lock(g_frameMutex);
			g_latestRawFrame = im.clone();
		}

		rawQueue.push(im,timestamp);

		if(frameCount % 30 == 0){
			cout << "Captured:"<<frameCount << " frames"<<endl;
		}
		auto loop_end = chrono::steady_clock::now();
		int time_ms = chrono::duration_cast<chrono::milliseconds>(loop_end-loop_start).count();
		cout << "1.CpatureThread: "<<time_ms<< endl;
	}
	cout << "Capture thread stopped"<<endl;
 }

 void PreprocessThread(){
	cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE();
	clahe->setClipLimit(2.0);
	clahe->setTilesGridSize(cv::Size(8,8));

	cout << "Preprocess thread started"<<endl;

	cv::Mat im;
	double timestamp;
	int processedCount = 0;

	static auto last_process_time = chrono::steady_clock::now();
	
	while(!g_bexiting){
		auto now = chrono::steady_clock::now();
		auto elapsed = chrono::duration_cast<chrono::milliseconds>(now-last_process_time).count();

		if(elapsed < 20){
			this_thread::sleep_for(chrono::milliseconds(5));
			continue;
		}
		last_process_time = now;

		if(rawQueue.pop(im,timestamp,10)){
			cv::Mat gray;
			cv::cvtColor(im,gray,cv::COLOR_BGR2GRAY);

			cv::Mat enhanced;
			//clahe->apply(gray,enhanced);
			enhanced = gray;
			{
				std::lock_guard<std::mutex> lock(g_frameMutex);
				g_latestProcessedFrame = enhanced.clone();
			}

			processedQueue.push(enhanced,timestamp);

			processedCount++;
		}
		auto end = chrono::steady_clock::now();
		auto time_ms = chrono::duration_cast<chrono::milliseconds>(end-now).count();
		cout << "2.ProcessThread: "<<time_ms<<endl;
	}
	cout << "Preprocess thread stopped,processed:"<<processedCount << " frames"<<endl;
 }

 void SLAMProgressThread(){
	 cv::Mat im;
	 double timestamp = 0;
	 int dynamicSkip = 3;
	 int lastProcessedID = 0;
	 int processedCount = 0;

	 while(!g_bexiting){

		processedCount++;

		if(g_avProgressTime > 250){
			dynamicSkip = 5;
		}else if(g_avProgressTime < 150){
			dynamicSkip = 3;
		}else{
			dynamicSkip = 4;
		}

		if(processedCount % dynamicSkip != 0){
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
			cout << "queue size: " << processedQueue.size() << endl;
			continue;
		}

		//static auto lastTime = chrono::steady_clock::now();
		//auto now = chrono::steady_clock::now();
		//if(chrono::duration_cast<chrono::milliseconds>(now-lastTime).count() < 50){
		//	continue;
		//}
		//lastTime = now;

		if(processedQueue.pop(im,timestamp,10)){
			auto start = chrono::steady_clock::now();
			g_pSLAM->TrackMonocular(im,timestamp);
			//std::this_thread::sleep_for(std::chrono::milliseconds(2));
			auto end = chrono::steady_clock::now();

			int time_ms = chrono::duration_cast<chrono::milliseconds>(end-start).count();
			cout << "4.SLAMProgressThread: "<<time_ms << endl;
			g_avProgressTime = g_avProgressTime * 0.9 + time_ms * 0.1;
		}
	 }
 }

 void DisplayThread(){
    cout << "Display thread started" << endl;

    cv::Mat rawIm, processedIm;
	int displaySkip = 0;

    while(!g_bexiting){
		auto loop_start = chrono::steady_clock::now();
		displaySkip++;

		if(displaySkip % 3 == 0){
			{
				std::lock_guard<std::mutex> lock(g_frameMutex);
				rawIm = g_latestRawFrame;
				processedIm = g_latestProcessedFrame;
			}
			// 显示
			if(!rawIm.empty()){
				cv::imshow("ORB-SLAM3: Camera", rawIm);
			}

			if(!processedIm.empty()){
				cv::imshow("ORB-SLAM3: Current Frame", processedIm);
			}
		}
        // GUI入口
		/*
        char key = cv::waitKey(1);

        // 把键盘也放这里
        if(key == 'q' || key == 'Q'){
            g_bexiting = true;

        }else if(key == 's' || key == 'S'){
            string visual_path = "/home/rock/workspace/ORB_SLAM3/visual_path";
            saveQueue.push(visual_path);
            cout << "Save requested" << endl;
        }
		*/
		auto loop_end = chrono::steady_clock::now();

		int time_ms = chrono::duration_cast<chrono::milliseconds>(loop_end-loop_start).count();
		cout << "3.DisplayThread-time: " << time_ms << endl; 
    }

    cv::destroyAllWindows();
    cout << "Display thread stopped" << endl;
}


 void SaveWorkerThread(){
	cout << "Save worker thread started"<<endl;

	string visual_path;
	string success_file = "/tmp/orb_save_success.flag";

	while(!g_bexiting){
		auto loop_start = chrono::steady_clock::now();
		if(saveQueue.pop(visual_path,100)){
			cout << "Saving visual path to:"<<visual_path << endl;
			remove(success_file.c_str());
		
			if(g_pSaver){
				bool success = g_pSaver->SaveVisualPath(visual_path);
				if(success){
					cout << "Save successfully"<<endl;
					ofstream flag(success_file.c_str());
					flag.close();
				}else{
					cerr << "Save failed"<<endl;
				}
			}
		}
		auto loop_end = chrono::steady_clock::now();

		int time_ms = chrono::duration_cast<chrono::milliseconds>(loop_end-loop_start).count();
		cout << "5.SaveWorkerThread: "<<time_ms << endl;
	}
	cout << "Save worker thread stopped" << endl;
 }

void CommandThread(){
	cout << "Command thread started" << endl;

	string trigger_file = "/tmp/orb_save_trigger.flag";
	//string success_file = "/tmp/orb_save_success.flag";
	string visual_path = "/home/rock/workspace/ORB_SLAM3/visual_path";
	
	while(!g_bexiting){
		auto loop_start = chrono::steady_clock::now();
		ifstream f(trigger_file);
		if(f.good()){
			f.close();
			cout << "Command:save trigger"<<endl;

			//remove(success_file.c_str());
			remove(trigger_file.c_str());
			saveQueue.push(visual_path);
			}
		usleep(50000);
		auto loop_end = chrono::steady_clock::now();

		int time_ms = chrono::duration_cast<chrono::milliseconds>(loop_end-loop_start).count();
		cout << "6.CommandThread: "<<time_ms << endl;
	}

	cout << "Command thread stopped" << endl;
}



 int main(int argc, char **argv)
 {
 	std::ios::sync_with_stdio(false);
	cin.tie(nullptr);
	
 	bool bexiting = false;
	if(argc != 3)
	{
	 cerr << endl << "Usage: ./mono_test path_to_vocabulary path_to_settings" << endl;
	 return 1;
	}
	cout << endl << "------- ORB-SLAM3 teach-Test Example -------" << endl;


	ORB_SLAM3::System SLAM(argv[1], argv[2], ORB_SLAM3::System::MONOCULAR, true);
	VisualPathSaver saver(&SLAM);

	g_pSLAM = &SLAM;
	g_pSaver = &saver;

	cout << "Start processing camera stream with 2 thread..."<<endl;
	cout << "Press 'Q' or 'q' to quit" << endl;

    thread capture(CaptureThread);
    thread preprocess(PreprocessThread);
    thread slam(SLAMProgressThread);
	thread display(DisplayThread);
    thread saveWorker(SaveWorkerThread);
    thread cmd(CommandThread);
	
    capture.join();
    preprocess.join();
    slam.join();
	display.join();
    saveWorker.join();
    cmd.join();


	// Stop all threads and cleanup
	if(g_bexiting){
		cout << "Shuting down SLAM..."<<endl;
		SLAM.Shutdown();		//对象用. 指针用->
		cout << "Done"<<endl;
	}
	return 0;
 }






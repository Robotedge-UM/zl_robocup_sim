// robocup_sim GT / kick-perception relay.
//
// 输入（域 10）：
//   /<robot>/imu/nav_all          基座位姿（仿真世界系 x/y/z + quat w,x,y,z）
//   /sim/ball_pose                球心世界坐标
//   /sim/goal_team_a|b            A/B 进攻球门世界坐标
//   /sim/target_override/<robot>  Point（可选，世界系）：在 goal_timeout_sec 内收到时替代该机器人的 target_destination
//                                 （如传球训练：传球者的目标 = 队友位置）；球门法线不变
//
// 输出（域 10）：
//   /soccer/ground_truth_pose/<robot>   Pose2D（brain GT；A 队 180° 翻转）
//   /soccer/ground_truth_ball/<robot>   Point（brain GT；A 队 180° 翻转）
//   /<robot>/perception/ball                    robot_interfaces/Ball（地面系，见下）
//   /<robot>/perception/target_point            Point（球在地面系，见下）
//   /<robot>/perception/target_destination      Point（进攻球门在基座系）
//   /<robot>/perception/target_goal_normal      Vector3（门外法线在基座系，从门内指向场内）
//   /<robot>/odometry/odom                      nav_msgs/Odometry, the robot's legacy odometry contract: position =
//                                               world-axis displacement since this node first saw the robot, orientation =
//                                               yaw relative to the yaw at that moment (the brain rotates the position into
//                                               its odom frame with the IMU yaw). Exact (no slip); teleports show as jumps.
//   Robots listed in brain_goal_target_robots get neither target_* goal topic from the relay: their brain's own
//   kick-target publisher (zl_io kick_targets, as on the robot) provides them, so brain aim overrides reach t4_kicking.
//
// 设计约束：
//   - 只依赖 nav_all + /sim/*，不依赖旧 bridge；
//   - 任何输入超时/NaN 时跳过本周期输出，绝不发布 NaN；
//   - GT 的 A 队翻转（x=-x,y=-y,theta=yaw+pi）与旧 brain_zl_bridge 一致；
//   - 球（perception/ball、target_point）按 robot_rl_manager 的约定发布在地面系：基座 xy 原点、只转偏航、
//     去掉横滚/俯仰（z = 球心相对基座的高度）。完整姿态的基座系会把地上的球随躯干前倾往前推
//     约 0.73*sin(pitch)（停球时 12-22 cm）。ball_frame:=base 恢复旧的基座系输出。视野判断仍在基座系里做。
//   - 球门（target_destination、target_goal_normal）用完整四元数 R(q)^T 转到基座/躯干系（t4_kicking 的约定：
//     适配器自己用 IMU 四元数做重力对齐）。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <cmath>

#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose2_d.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <robot_interfaces/msg/ball.hpp>
#include <robot_interfaces/msg/joint_states.hpp>
#include <yesense_interface/msg/nav_all.hpp>

namespace {

constexpr double kPi = 3.14159265358979323846;

double WrapPi(double a) {
  while (a > kPi) a -= 2.0 * kPi;
  while (a < -kPi) a += 2.0 * kPi;
  return a;
}

struct Rot3 {
  std::array<double, 9> r{};  // row-major: v_world = R * v_base
};

Rot3 RotationFromQuat(double w, double x, double y, double z) {
  const double n = std::sqrt(w * w + x * x + y * y + z * z);
  if (n < 1e-9) return Rot3{};
  w /= n; x /= n; y /= n; z /= n;
  Rot3 out;
  out.r = {
      1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w),
      2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y),
  };
  return out;
}

double YawFromQuat(double w, double x, double y, double z) {
  const double n = std::sqrt(w * w + x * x + y * y + z * z);
  if (n < 1e-9) return 0.0;
  w /= n; x /= n; y /= n; z /= n;
  return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
}

// v_base = R^T * (v_world - p_world)
void WorldToBase(const Rot3& rot, const std::array<double, 3>& p_world,
                 double vx, double vy, double vz, double* bx, double* by, double* bz) {
  const double dx = vx - p_world[0];
  const double dy = vy - p_world[1];
  const double dz = vz - p_world[2];
  const auto& r = rot.r;
  *bx = r[0] * dx + r[3] * dy + r[6] * dz;
  *by = r[1] * dx + r[4] * dy + r[7] * dz;
  *bz = r[2] * dx + r[5] * dy + r[8] * dz;
}

Rot3 Mul(const Rot3& a, const Rot3& b) {
  Rot3 out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += a.r[i * 3 + k] * b.r[k * 3 + j];
      out.r[i * 3 + j] = s;
    }
  }
  return out;
}

Rot3 Rz(double a) {
  const double c = std::cos(a), s = std::sin(a);
  Rot3 out;
  out.r = {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
  return out;
}

Rot3 Ry(double a) {
  const double c = std::cos(a), s = std::sin(a);
  Rot3 out;
  out.r = {c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c};
  return out;
}

std::array<double, 3> Mul(const Rot3& r, const std::array<double, 3>& v) {
  return {r.r[0] * v[0] + r.r[1] * v[1] + r.r[2] * v[2],
          r.r[3] * v[0] + r.r[4] * v[1] + r.r[5] * v[2],
          r.r[6] * v[0] + r.r[7] * v[1] + r.r[8] * v[2]};
}

// Z01 head chain (same constants as zl robot_external/head_pose.py):
// torso -> head_yaw -> head_pitch -> camera optical (x right, y down, z forward).
constexpr double kHeadYawX = 0.0005;
constexpr double kHeadYawZ = 0.325;
constexpr double kHeadPitchZ = 0.054;
constexpr double kCameraX = 0.065162;
constexpr double kCameraZ = 0.0934945;
constexpr double kCameraTilt = 0.628319;  // 36 deg

void HeadCameraInBase(double yaw, double pitch, Rot3* rot, std::array<double, 3>* pos) {
  const Rot3 rz = Rz(yaw);
  const Rot3 r_head = Mul(rz, Ry(pitch));
  const Rot3 r_optical = RotationFromQuat(0.5, -0.5, 0.5, -0.5);  // (-0.5,0.5,-0.5,0.5)
  *rot = Mul(Mul(r_head, Ry(kCameraTilt)), r_optical);
  const auto pitch_off = Mul(rz, std::array<double, 3>{{0.0, 0.0, kHeadPitchZ}});
  const auto cam_off = Mul(r_head, std::array<double, 3>{{kCameraX, 0.0, kCameraZ}});
  *pos = {kHeadYawX + pitch_off[0] + cam_off[0],
          pitch_off[1] + cam_off[1],
          kHeadYawZ + pitch_off[2] + cam_off[2]};
}

bool InHeadFov(const Rot3& rot, const std::array<double, 3>& pos,
               const std::array<double, 3>& p_base, double fov_h, double fov_v) {
  const double dx = p_base[0] - pos[0];
  const double dy = p_base[1] - pos[1];
  const double dz = p_base[2] - pos[2];
  const auto& r = rot.r;
  const double cx = r[0] * dx + r[3] * dy + r[6] * dz;
  const double cy = r[1] * dx + r[4] * dy + r[7] * dz;
  const double cz = r[2] * dx + r[5] * dy + r[8] * dz;
  if (cz <= 1e-6) return false;
  return std::fabs(std::atan2(cx, cz)) <= 0.5 * fov_h &&
         std::fabs(std::atan2(cy, cz)) <= 0.5 * fov_v;
}

// A 队 = robot_01..03，B 队 = robot_04..06（与 sim 的固定队伍映射一致）。
bool IsTeamA(const std::string& name) {
  if (name.size() < 2) return true;
  const std::string suffix = name.substr(name.size() - 2);
  try {
    const int idx = std::stoi(suffix);
    return idx >= 1 && idx <= 3;
  } catch (...) {
    return true;
  }
}

struct RobotEntry {
  std::string name;
  bool team_a{true};
  bool goal_from_brain{false};   // target_destination / target_goal_normal come from this robot's brain
  yesense_interface::msg::NavAll nav;
  bool has_nav{false};
  double nav_stamp_sec{0.0};
  double head_yaw{0.0};
  double head_pitch{0.0};
  geometry_msgs::msg::Point target_override;
  double target_override_stamp_sec{-1.0};
  rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr target_override_sub;
  bool has_odom_origin{false};
  double odom_x0{0.0}, odom_y0{0.0}, odom_yaw0{0.0};

  rclcpp::Publisher<geometry_msgs::msg::Pose2D>::SharedPtr gt_pose_pub;
  rclcpp::Publisher<geometry_msgs::msg::Point>::SharedPtr gt_ball_pub;
  rclcpp::Publisher<robot_interfaces::msg::Ball>::SharedPtr ball_pub;
  rclcpp::Publisher<geometry_msgs::msg::Point>::SharedPtr target_point_pub;
  rclcpp::Publisher<geometry_msgs::msg::Point>::SharedPtr target_dest_pub;
  rclcpp::Publisher<geometry_msgs::msg::Vector3>::SharedPtr goal_normal_pub;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub;
};

class SimRelayNode : public rclcpp::Node {
 public:
  SimRelayNode() : rclcpp::Node("sim_relay_node") {
    const std::string robots_param =
        this->declare_parameter<std::string>("robots", "robot_01 robot_02 robot_03");
    publish_hz_ = this->declare_parameter<double>("publish_hz", 100.0);
    ball_hz_ = this->declare_parameter<double>("ball_publish_hz", 50.0);
    nav_timeout_sec_ = this->declare_parameter<double>("nav_timeout_sec", 0.5);
    ball_timeout_sec_ = this->declare_parameter<double>("ball_timeout_sec", 0.5);
    goal_timeout_sec_ = this->declare_parameter<double>("goal_timeout_sec", 1.0);
    perception_source_ = this->declare_parameter<std::string>("perception_source", "gt");
    goal_normal_outward_ = this->declare_parameter<bool>("goal_normal_outward", true);
    fov_h_deg_ = this->declare_parameter<double>("fov_h_deg", 89.0);
    fov_v_deg_ = this->declare_parameter<double>("fov_v_deg", 58.0);
    // ground (robot_rl_manager contract: base xy origin, yaw only) | base (full attitude, the old output)
    ball_frame_base_ = (this->declare_parameter<std::string>("ball_frame", "ground") == "base");
    yolo_ = (perception_source_ == "yolo");
    fov_ = (perception_source_ == "fov");
    if (perception_source_ != "gt" && !yolo_ && !fov_) {
      RCLCPP_WARN(this->get_logger(), "perception_source=%s 不支持，按 gt 运行",
                  perception_source_.c_str());
      perception_source_ = "gt";
      yolo_ = false;
      fov_ = false;
    }

    const std::string brain_goal_param =
        this->declare_parameter<std::string>("brain_goal_target_robots", "");
    std::istringstream iss(robots_param);
    std::string name;
    while (iss >> name) {
      auto entry = std::make_shared<RobotEntry>();
      entry->name = name;
      entry->team_a = IsTeamA(name);
      std::istringstream bss(brain_goal_param);
      for (std::string b; bss >> b;) {
        if (b == name) entry->goal_from_brain = true;
      }
      robots_.push_back(entry);
    }
    if (robots_.empty()) {
      RCLCPP_ERROR(this->get_logger(), "robots 参数为空");
      throw std::runtime_error("robots 参数为空");
    }

    for (auto& entry : robots_) {
      entry->gt_pose_pub = this->create_publisher<geometry_msgs::msg::Pose2D>(
          "/soccer/ground_truth_pose/" + entry->name, 10);
      entry->gt_ball_pub = this->create_publisher<geometry_msgs::msg::Point>(
          "/soccer/ground_truth_ball/" + entry->name, 10);
      entry->ball_pub = this->create_publisher<robot_interfaces::msg::Ball>(
          "/" + entry->name + "/perception/ball", 10);
      entry->target_point_pub = this->create_publisher<geometry_msgs::msg::Point>(
          "/" + entry->name + "/perception/target_point", 10);
      entry->target_dest_pub = this->create_publisher<geometry_msgs::msg::Point>(
          "/" + entry->name + "/perception/target_destination", 10);
      entry->goal_normal_pub = this->create_publisher<geometry_msgs::msg::Vector3>(
          "/" + entry->name + "/perception/target_goal_normal", 10);
      entry->odom_pub = this->create_publisher<nav_msgs::msg::Odometry>(
          "/" + entry->name + "/odometry/odom", rclcpp::SensorDataQoS());
      RobotEntry* raw = entry.get();
      entry->target_override_sub = this->create_subscription<geometry_msgs::msg::Point>(
          "/sim/target_override/" + entry->name, rclcpp::QoS(10),
          [this, raw](const geometry_msgs::msg::Point::SharedPtr msg) {
            raw->target_override = *msg;
            raw->target_override_stamp_sec = this->now().seconds();
          });
    }

    // nav_all：200 Hz，best_effort（与 sim / zl 契约一致）。
    auto nav_qos = rclcpp::SensorDataQoS();
    for (size_t i = 0; i < robots_.size(); ++i) {
      const std::string topic = "/" + robots_[i]->name + "/imu/nav_all";
      nav_subs_.push_back(this->create_subscription<yesense_interface::msg::NavAll>(
          topic, nav_qos,
          [this, i](const yesense_interface::msg::NavAll::SharedPtr msg) {
            auto& e = *robots_[i];
            e.nav = *msg;
            e.has_nav = true;
            e.nav_stamp_sec = this->now().seconds();
          }));
    }

    // 头部关节角：perception_source=fov 时用 Z01 头部链判断球是否在相机视场。
    for (size_t i = 0; i < robots_.size(); ++i) {
      if (!fov_) break;
      const std::string topic = "/" + robots_[i]->name + "/driver/joint_states";
      joint_subs_.push_back(this->create_subscription<robot_interfaces::msg::JointStates>(
          topic, nav_qos,
          [this, i](const robot_interfaces::msg::JointStates::SharedPtr msg) {
            auto& e = *robots_[i];
            for (const auto& s : msg->states) {
              if (s.joint_name == "head_yaw") {
                e.head_yaw = s.position;
              } else if (s.joint_name == "head_pitch") {
                e.head_pitch = s.position;
              }
            }
          }));
    }

    ball_sub_ = this->create_subscription<geometry_msgs::msg::Point>(
        "/sim/ball_pose", rclcpp::QoS(10),
        [this](const geometry_msgs::msg::Point::SharedPtr msg) {
          ball_ = *msg;
          has_ball_ = true;
          ball_stamp_sec_ = this->now().seconds();
        });
    goal_a_sub_ = this->create_subscription<geometry_msgs::msg::Point>(
        "/sim/goal_team_a", rclcpp::QoS(10),
        [this](const geometry_msgs::msg::Point::SharedPtr msg) {
          goal_a_ = *msg;
          has_goal_a_ = true;
          goal_a_stamp_sec_ = this->now().seconds();
        });
    goal_b_sub_ = this->create_subscription<geometry_msgs::msg::Point>(
        "/sim/goal_team_b", rclcpp::QoS(10),
        [this](const geometry_msgs::msg::Point::SharedPtr msg) {
          goal_b_ = *msg;
          has_goal_b_ = true;
          goal_b_stamp_sec_ = this->now().seconds();
        });

    const double hz = std::max(1.0, publish_hz_);
    timer_ = this->create_wall_timer(
        std::chrono::duration<double>(1.0 / hz), std::bind(&SimRelayNode::Tick, this));

    RCLCPP_INFO(this->get_logger(),
                "sim_relay ready: robots=%zu publish_hz=%.1f ball_hz=%.1f "
                "nav_timeout=%.2f ball_timeout=%.2f goal_timeout=%.2f perception_source=%s",
                robots_.size(), publish_hz_, ball_hz_, nav_timeout_sec_, ball_timeout_sec_,
                goal_timeout_sec_, perception_source_.c_str());
    for (const auto& e : robots_) {
      if (e->goal_from_brain) {
        RCLCPP_INFO(this->get_logger(), "%s: goal target from its brain (relay does not publish it)",
                    e->name.c_str());
      }
    }
  }

 private:
  void Tick() {
    const double now = this->now().seconds();
    const bool ball_ok = has_ball_ && (now - ball_stamp_sec_) <= ball_timeout_sec_ &&
                         std::isfinite(ball_.x) && std::isfinite(ball_.y) && std::isfinite(ball_.z);
    const bool goal_a_ok = has_goal_a_ && (now - goal_a_stamp_sec_) <= goal_timeout_sec_ &&
                           std::isfinite(goal_a_.x) && std::isfinite(goal_a_.y);
    const bool goal_b_ok = has_goal_b_ && (now - goal_b_stamp_sec_) <= goal_timeout_sec_ &&
                           std::isfinite(goal_b_.x) && std::isfinite(goal_b_.y);

    ++tick_count_;
    const double ratio = (ball_hz_ > 0.0) ? (publish_hz_ / ball_hz_) : 1.0;
    const bool publish_perception = (tick_count_ % std::max(1L, static_cast<long>(std::llround(ratio)))) == 0;

    for (auto& e : robots_) {
      if (!e->has_nav || (now - e->nav_stamp_sec) > nav_timeout_sec_) {
        continue;
      }
      const auto& nav = e->nav;
      const double px = nav.pos.longitude;
      const double py = nav.pos.latitude;
      const double pz = nav.pos.altitude;
      if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
        continue;
      }
      const double qw = nav.quat.q0;
      const double qx = nav.quat.q1;
      const double qy = nav.quat.q2;
      const double qz = nav.quat.q3;
      const double yaw = YawFromQuat(qw, qx, qy, qz);

      // ---- brain GT（A 队翻转 180°；与旧 bridge 一致）----
      geometry_msgs::msg::Pose2D gt_pose;
      gt_pose.x = e->team_a ? -px : px;
      gt_pose.y = e->team_a ? -py : py;
      gt_pose.theta = e->team_a ? WrapPi(yaw + kPi) : yaw;
      e->gt_pose_pub->publish(gt_pose);

      // ---- zl odometry (legacy contract, see header) ----
      if (!e->has_odom_origin) {
        e->odom_x0 = px;
        e->odom_y0 = py;
        e->odom_yaw0 = yaw;
        e->has_odom_origin = true;
      }
      nav_msgs::msg::Odometry odom;
      odom.header.stamp = this->now();
      odom.header.frame_id = "odom";
      odom.child_frame_id = "base_link";
      odom.pose.pose.position.x = px - e->odom_x0;
      odom.pose.pose.position.y = py - e->odom_y0;
      const double yaw_rel = WrapPi(yaw - e->odom_yaw0);
      odom.pose.pose.orientation.z = std::sin(yaw_rel / 2.0);
      odom.pose.pose.orientation.w = std::cos(yaw_rel / 2.0);
      e->odom_pub->publish(odom);

      if (!ball_ok) continue;
      // yolo: the YOLO node publishes the brain's ball, and only while it detects it, so the brain
      // never sees the true ball position and loses the ball the way a real robot does.
      if (!yolo_) {
        geometry_msgs::msg::Point gt_ball;
        gt_ball.x = e->team_a ? -ball_.x : ball_.x;
        gt_ball.y = e->team_a ? -ball_.y : ball_.y;
        gt_ball.z = ball_.z;
        e->gt_ball_pub->publish(gt_ball);
      }

      if (!publish_perception) continue;
      const bool goal_ok = e->team_a ? goal_a_ok : goal_b_ok;
      if (!goal_ok) continue;
      const auto& goal = e->team_a ? goal_a_ : goal_b_;

      // ---- 感知量：完整姿态转到基座系 ----
      const Rot3 rot = RotationFromQuat(qw, qx, qy, qz);
      const std::array<double, 3> p_world{{px, py, pz}};
      double bx = 0.0, by = 0.0, bz = 0.0;

      // gt = always; fov = GT only while the ball is inside the head-camera FOV
      // (a zero-confidence sentinel otherwise, so the RL manager always has a
      // ball input and the adapter reads it as "not seen"); yolo = the external
      // YOLO node owns the ball topics.
      if (!yolo_) {
        WorldToBase(rot, p_world, ball_.x, ball_.y, ball_.z, &bx, &by, &bz);
        bool visible = true;
        if (fov_) {
          Rot3 cam_rot;
          std::array<double, 3> cam_pos{};
          HeadCameraInBase(e->head_yaw, e->head_pitch, &cam_rot, &cam_pos);
          visible = InHeadFov(cam_rot, cam_pos, {bx, by, bz},
                              fov_h_deg_ * kPi / 180.0, fov_v_deg_ * kPi / 180.0);
        }
        // output frame: ground (yaw only) unless ball_frame:=base; the FOV test above stays in the base frame
        double ox = bx, oy = by, oz = bz;
        if (!ball_frame_base_) {
          const double dx = ball_.x - px, dy = ball_.y - py;
          const double cy = std::cos(yaw), sy = std::sin(yaw);
          ox = cy * dx + sy * dy;
          oy = -sy * dx + cy * dy;
          oz = ball_.z - pz;
        }
        robot_interfaces::msg::Ball ball_msg;
        ball_msg.header.stamp = this->now();
        ball_msg.header.frame_id = e->name + (ball_frame_base_ ? "/base" : "/ground");
        ball_msg.x = visible ? ox : 0.0;
        ball_msg.y = visible ? oy : 0.0;
        ball_msg.confidence = visible ? 100.0 : 0.0;
        e->ball_pub->publish(ball_msg);

        geometry_msgs::msg::Point target_point;
        target_point.x = visible ? ox : 0.0;
        target_point.y = visible ? oy : 0.0;
        target_point.z = visible ? oz : 0.0;
        e->target_point_pub->publish(target_point);
      }

      if (e->goal_from_brain) {
        continue;   // the brain publishes this robot's goal target (last step of the loop)
      }
      const bool override_ok = e->target_override_stamp_sec >= 0.0 &&
                               (now - e->target_override_stamp_sec) <= goal_timeout_sec_ &&
                               std::isfinite(e->target_override.x) && std::isfinite(e->target_override.y);
      const auto& dest = override_ok ? e->target_override : goal;
      WorldToBase(rot, p_world, dest.x, dest.y, dest.z, &bx, &by, &bz);
      geometry_msgs::msg::Point target_dest;
      target_dest.x = bx;
      target_dest.y = by;
      target_dest.z = bz;
      e->target_dest_pub->publish(target_dest);

      // 进攻方向（世界系）：A = -x，B = +x；转到基座系并归一化。
      // perception/target_goal_normal 的约定（zl_robot t4_kicking：破门方向 = -法线）是球门的
      // 门外法线（从门内指向场内），即进攻方向取反；goal_normal_outward:=false 发布进攻方向本身。
      const double dir_x = (e->team_a ? -1.0 : 1.0) * (goal_normal_outward_ ? -1.0 : 1.0);
      double nx = 0.0, ny = 0.0, nz = 0.0;
      WorldToBase(rot, std::array<double, 3>{{0.0, 0.0, 0.0}}, dir_x, 0.0, 0.0,
                  &nx, &ny, &nz);
      const double n = std::sqrt(nx * nx + ny * ny + nz * nz);
      if (n > 1e-9) {
        nx /= n; ny /= n; nz /= n;
      }
      geometry_msgs::msg::Vector3 normal;
      normal.x = nx;
      normal.y = ny;
      normal.z = nz;
      e->goal_normal_pub->publish(normal);
    }
  }

  double publish_hz_{100.0};
  double ball_hz_{50.0};
  double nav_timeout_sec_{0.5};
  double ball_timeout_sec_{0.5};
  double goal_timeout_sec_{1.0};
  std::string perception_source_{"gt"};
  bool goal_normal_outward_{true};
  bool yolo_{false};
  bool fov_{false};
  double fov_h_deg_{89.0};
  double fov_v_deg_{58.0};
  bool ball_frame_base_{false};
  long tick_count_{0};

  std::vector<std::shared_ptr<RobotEntry>> robots_;
  std::vector<rclcpp::Subscription<yesense_interface::msg::NavAll>::SharedPtr> nav_subs_;
  std::vector<rclcpp::Subscription<robot_interfaces::msg::JointStates>::SharedPtr> joint_subs_;

  geometry_msgs::msg::Point ball_;
  bool has_ball_{false};
  double ball_stamp_sec_{0.0};
  geometry_msgs::msg::Point goal_a_;
  geometry_msgs::msg::Point goal_b_;
  bool has_goal_a_{false};
  bool has_goal_b_{false};
  double goal_a_stamp_sec_{0.0};
  double goal_b_stamp_sec_{0.0};

  rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr ball_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr goal_a_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr goal_b_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<SimRelayNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}

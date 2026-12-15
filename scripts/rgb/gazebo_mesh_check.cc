// Load the actual exported world into Gazebo 11 / ODE and test collisions.
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>

int main(int argc, char **argv) {
  if (argc != 4) return 2;
  std::cerr << "Starting Gazebo server\n";
  gazebo::setupServer();
  std::cerr << "Loading exported world\n";
  auto world = gazebo::loadWorld(argv[1]);
  if (!world) return 3;
  std::cerr << "World loaded; starting physics\n";
  world->SetPaused(false);
  gazebo::runWorld(world, 2);
  auto model = world->ModelByName("rgb_mesh_pilot");
  if (!model) return 4;
  auto link = model->GetLink("environment");
  if (!link || link->GetCollisions().size() != 17) return 5;
  auto ray = boost::dynamic_pointer_cast<gazebo::physics::RayShape>(world->Physics()->CreateShape("ray", gazebo::physics::CollisionPtr()));
  std::ifstream input(argv[2]);
  std::ofstream output(argv[3]);
  output << "{\"gazebo_version\":\"11\",\"physics\":\"ode\",\"collision_shapes\":" << link->GetCollisions().size() << ",\"rays\":[";
  bool all = true, first = true;
  std::string id, expected;
  double sx,sy,sz,ex,ey,ez,distance,tolerance;
  while (input >> id >> sx >> sy >> sz >> ex >> ey >> ez >> expected >> distance >> tolerance) {
    ray->SetPoints({sx,sy,sz},{ex,ey,ez});
    double actual; std::string entity;
    ray->GetIntersection(actual, entity);
    bool passed = expected == "clear" ? entity.empty() :
        entity.find(expected) != std::string::npos && std::abs(actual-distance) < tolerance;
    if (!first) output << ','; first = false;
    output << "{\"id\":\"" << id << "\",\"entity\":\"" << entity << "\",\"distance\":" << actual << ",\"expected_distance\":" << distance << ",\"passed\":" << (passed?"true":"false") << '}';
    all &= passed;
  }
  // Drop two small boxes: one on observed floor, one on a tabletop. Geometry
  // import and real contact response are checked, beyond XML/mesh validation.
  struct Drop { std::string name; double x,y,z,start; };
  std::vector<Drop> drops;
  std::ifstream cases(std::string(argv[2])+".drops");
  Drop drop;
  while (cases >> drop.name >> drop.x >> drop.y >> drop.z >> drop.start) drops.push_back(drop);
  for (const auto &d : drops) {
    std::ostringstream sdf;
    sdf << "<sdf version='1.6'><model name='" << d.name << "'><pose>" << d.x << ' ' << d.y << ' ' << d.start << " 0 0 0</pose><link name='body'><inertial><mass>0.1</mass><inertia><ixx>0.00004</ixx><iyy>0.00004</iyy><izz>0.00004</izz></inertia></inertial><collision name='box'><geometry><box><size>0.05 0.05 0.05</size></box></geometry><surface><friction><ode><mu>1</mu><mu2>1</mu2></ode></friction></surface></collision></link></model></sdf>";
    world->InsertModelString(sdf.str());
  }
  std::cerr << "Running dynamic contact checks\n";
  gazebo::runWorld(world, 2500);
  output << "],\"dynamic_drops\":[";first=true;
  for (const auto &d : drops) {
    auto object=world->ModelByName(d.name);
    double z=object?object->WorldPose().Pos().Z():-100.;
    bool passed=object && std::abs(z-d.z)<.035 && std::abs(object->WorldLinearVel().Z())<.05;
    if (!first) output << ',';first=false;
    output << "{\"id\":\"" << d.name << "\",\"resting_z\":" << z << ",\"expected_z\":" << d.z << ",\"passed\":" << (passed?"true":"false") << '}';
    all &= passed;
  }
  output << "],\"passed\":" << (all?"true":"false") << '}';output.close();
  ray.reset();gazebo::shutdown();
  return all?0:6;
}

enum Operation{
    Add,
    Sub,
    Mul,
    Div,
    Assign,
}


use std::assert_ne;

use crate::math::*;
use crate::math::vec::Vec4;

#[derive(Copy, Clone)]
enum Input{
    Vec4(Vec4)
}

impl std::ops::Add for Input{
    type Output = Self;
    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Input::Vec4(v1), Input::Vec4(other)) => Input::Vec4(v1 + other),
        }
    }
}
impl std::ops::Sub for Input{
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        match (self, other) {
            (Input::Vec4(v1), Input::Vec4(other)) => Input::Vec4(v1 - other),
        }
    }
}
impl std::ops::Mul for Input{
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        match (self, other) {
            (Input::Vec4(v1), Input::Vec4(other)) => Input::Vec4(v1 * other),
        }
    }
}

impl std::ops::Div for Input{
    type Output = Self;
    fn div(self, other: Self) -> Self {
        match (self, other) {
            (Input::Vec4(v1), Input::Vec4(other)) => Input::Vec4(v1 / other),
        }
    }
}


impl std::ops::AddAssign for Input{
    fn add_assign(&mut self, other: Self) {
        self = match (self, other) {
            (Input::Vec4(v1), Input::Vec4(other)) => &mut Input::Vec4(*v1 + other),
        };
    }
}
impl std::ops::SubAssign for Input{
    fn sub_assign(&mut self, other: Self)  {
        self = match (self, other) {
            (Input::Vec4(v1), Input::Vec4(other)) => &mut Input::Vec4(*v1 - other),
        }
    }
}
impl std::ops::MulAssign for Input{
    fn mul_assign(&mut self, other: Self) {
        self = match (self, other) {
            (Input::Vec4(v1), Input::Vec4(other)) => &mut Input::Vec4(*v1 * other),
        }
    }
}

impl std::ops::DivAssign for Input{
    fn div_assign(&mut self, other: Self)  {
        self = match (self, other) {
            (Input::Vec4(v1), Input::Vec4(other)) => &mut Input::Vec4(*v1 / other),
        }
    }
}


struct Node<'a>
{
    children: Vec<Node<'a>>,
    parent:  Option<&'a Node<'a>>,
    operation: Operation,
    leaf_inputs: Option<Vec<Input>>,
}

impl<'a> Node<'a>{
    fn new(operation: Operation, leaf_inputs: &mut Option<Vec<Input>>) -> Node<'a>{
        Node{
            operation, leaf_inputs: leaf_inputs.clone(), children: if leaf_inputs.is_some(){ Vec::with_capacity(128)}  else {vec![]}, parent: None
        }
    }

    fn add_child(&mut self, child: Node<'a>){
        self.children.push(child);
    }

    fn do_op(&mut self) -> Input{
        if self.leaf_inputs.is_some(){
            assert_ne!(self.leaf_inputs.as_mut().unwrap().len(), 0);
            let mut first_leaf_child = self.leaf_inputs.as_mut().unwrap()[0];
            for i in 1..self.leaf_inputs.as_ref().unwrap().len(){
                match self.operation {
                    Operation::Add => {
                        first_leaf_child += self.leaf_inputs.as_ref().unwrap()[i];
                    }
                    Operation::Sub => {
                        first_leaf_child -= self.leaf_inputs.as_ref().unwrap()[i];
                    }
                    Operation::Mul => {
                        first_leaf_child *= self.leaf_inputs.as_ref().unwrap()[i];
                    }
                    Operation::Div => {
                        first_leaf_child /= self.leaf_inputs.as_ref().unwrap()[i];
                    }
                    Operation::Assign => {
                        assert_eq!(self.leaf_inputs.as_ref().unwrap().len(), 1);
                    }
                }
            } 
            first_leaf_child
        }else {
            assert_ne!(self.children.len(), 0);
            let mut first_leaf_child = self.children[0].do_op();
            for i in 1..self.children.len(){
                match self.operation {
                    Operation::Add => {
                        first_leaf_child += self.children[i].do_op();
                    }
                    Operation::Sub => {
                        first_leaf_child -= self.children[i].do_op();
                    }
                    Operation::Mul => {
                        first_leaf_child *= self.children[i].do_op();
                    }
                    Operation::Div => {
                        first_leaf_child /= self.children[i].do_op();
                    }
                    Operation::Assign => {
                        assert_eq!(self.children.len(), 1);
                    }
                }
            } 
            first_leaf_child
            
        }
    }
}